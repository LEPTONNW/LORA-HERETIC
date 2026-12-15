# SPDX-License-Identifier: AGPL-3.0-or-later
"""One layer of code logits. Replay the stochastic relaxation a tile at a time."""
from __future__ import annotations

import math

import numpy as np
import torch

from .quant_codes import SPECS, expand, repack
from .quant_memory import MIB

TILE = 32 * MIB
SEED = 314159


def storage(packed):
    """Dense BF16 alternatives and FP32 logits, accumulated gradient and Lion state."""
    total = 0
    for p in packed.values():
        count, width = SPECS[p.kind.name]
        total += math.prod(p.shape) // width * count * (2 * width + 12)
    return total


class Transfers:
    """Overlap copying the next CPU tile with work on the current CUDA tile."""

    def __init__(self, device, streamed, tile_bytes=TILE):
        self.device = device
        self.capacity = tile_bytes
        self.copy = None
        if streamed and device.type == "cuda":
            self.copy = torch.cuda.Stream(device=device)
            self.host = [torch.empty(tile_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
            self.tiles = [torch.empty_like(buf, device=device) for buf in self.host]
            self.sent = [None, None]
            self.consumed = [None, None]

    def close(self):
        if self.copy is not None:
            self.copy.synchronize()

    def chunks(self, source):
        slot = 0
        for name, data in source.items():
            size = self.capacity // data[0].nbytes
            for start in range(0, len(data), size):
                span = slice(start, start + size)
                src = data[span]
                if src.device.type == self.device.type:
                    yield name, span, src
                    continue
                # The host slot is free once its DMA is finished. The device slot
                # must also wait for the previous consumer before being overwritten.
                compute = torch.cuda.current_stream(self.device)
                if self.sent[slot] is not None:
                    self.sent[slot].synchronize()
                cpu = self.host[slot][:src.nbytes].view(src.dtype).view_as(src)
                gpu = self.tiles[slot][:src.nbytes].view(src.dtype).view_as(src)
                cpu.copy_(src)
                if self.consumed[slot] is not None:
                    self.copy.wait_event(self.consumed[slot])
                with torch.cuda.stream(self.copy):
                    gpu.copy_(cpu, non_blocking=True)
                    self.sent[slot] = self.copy.record_event()
                compute.wait_event(self.sent[slot])
                yield name, span, gpu
                self.consumed[slot] = compute.record_event()
                slot = 1 - slot


def probabilities(logits, temperature, generator):
    noise = -torch.empty_like(logits).exponential_(generator=generator).clamp_min_(1e-20).log_()
    return ((logits + noise) / temperature).softmax(1)


def code_gradient(probs, options, adjoint, temperature):
    """Vector-Jacobian product of softmax(logits + Gumbel) and the decoded code vectors."""
    values = torch.bmm(options, adjoint.to(options.dtype).unsqueeze(-1)).squeeze(-1).float()
    return probs * (values - (probs * values).sum(1, keepdim=True)) / temperature


class CodeSearch:
    """Retain the initial code at slot zero and optimize all projections together."""

    def __init__(self, packed, device, transfers, *, gpu_bytes=None):
        self.device = device
        self.transfers = transfers
        self.options, self.logits, self.grad, self.moments = {}, {}, {}, {}
        cache = device if gpu_bytes is None else torch.device("cpu")
        for name, p in packed.items():
            table = expand(p, cache)
            self.options[name] = table
            where = device
            if gpu_bytes is not None:
                needed = 8 * math.prod(table.shape[:2])
                if needed > gpu_bytes:
                    where = cache
                else:
                    gpu_bytes -= needed
            scores = torch.zeros(table.shape[:2], dtype=torch.float32, device=where)
            # Anchor the first validation to the input assignment. Later Lion
            # updates can cross this margin and select another legal code.
            scores[:, 0] = .45
            self.logits[name] = scores
            self.grad[name] = torch.zeros_like(scores)
            self.moments[name] = torch.zeros_like(scores, device=cache)

    @torch.no_grad()
    def initialize(self, reference):
        """Prefer nearby codes according to source error, keeping slot zero initially."""
        for name, span, options in self.transfers.chunks(self.options):
            x = reference[name].reshape(-1, options.shape[-1])[span].to(self.device).float()
            vectors = options.float()
            distance = (vectors - x[:, None, :]).square().sum(2)
            # Normalize by the least expensive change of code. A unit move is
            # comparable across the different scales of each GGML group.
            separation = (vectors[:, 1:] - vectors[:, :1]).square().sum(2)
            unit = separation.amin(1, keepdim=True).clamp_min_(1.e-24)
            relative = (distance[:, 1:] - distance.amin(1, keepdim=True)) / unit
            self.logits[name][span, 1:].copy_(relative.clamp_(0, 1).mul_(-.7))

    @torch.no_grad()
    def draw(self, weights, temperature, seed):
        rng = torch.Generator(device=self.device).manual_seed(seed)
        for name, span, options in self.transfers.chunks(self.options):
            scores = self.logits[name][span].to(self.device)
            probs = probabilities(scores, temperature, rng)
            mix = torch.bmm(probs.to(options.dtype).unsqueeze(1), options).squeeze(1)
            weights[name].view(-1, options.shape[-1])[span].copy_(mix)

    @torch.no_grad()
    def backward(self, weights, temperature, seed):
        # The same tile order and seed replay this microbatch's noise exactly.
        # The weight gradient already includes the accumulation normalization.
        rng = torch.Generator(device=self.device).manual_seed(seed)
        for name, span, options in self.transfers.chunks(self.options):
            scores = self.logits[name][span].to(self.device)
            probs = probabilities(scores, temperature, rng)
            adj = weights[name].grad.view(-1, options.shape[-1])[span].to(self.device)
            dst = self.grad[name][span]
            dst.add_(code_gradient(probs, options, adj, temperature).to(dst.device))
        for w in weights.values():
            w.grad = None

    @torch.no_grad()
    def update(self, lr):
        for name, span, moment in self.transfers.chunks(self.moments):
            param = self.logits[name][span]
            grad = self.grad[name][span]
            g = grad.to(self.device)
            score = param.to(self.device)
            score.add_(torch.lerp(moment, g, .1).sign_(), alpha=-lr).clamp_(-8, 8)
            moment.lerp_(g, .05)
            if score.device != param.device:
                param.copy_(score)
            if moment.device != self.moments[name].device:
                self.moments[name][span].copy_(moment)
            grad.zero_()
        # Check once per projection rather than synchronizing every tile.
        if any(not torch.isfinite(m.view(-1).norm()) for m in self.moments.values()):
            raise ValueError("Invalid Gumbel code gradient")

    @torch.no_grad()
    def candidate(self, packed, gains):
        result, changed = {}, {}
        for name, p in packed.items():
            scores = self.logits[name]
            # An int64 argmax of a large Q5 projection would occupy almost 1 GiB.
            indices = torch.empty(len(scores), dtype=torch.uint8)
            for start in range(0, len(scores), 2**20):
                span = slice(start, start + 2**20)
                indices[span].copy_(scores[span].argmax(1).byte())
            changed[name] = int(np.count_nonzero(indices.numpy()))
            result[name] = repack(p, indices, gains[name])
        return result, changed

    def metadata(self):
        return dict(candidate_bytes=sum(t.nbytes for t in self.options.values()),
                    host_bytes=sum(t.nbytes for pool in (self.options, self.logits, self.grad, self.moments)
                                   for t in pool.values() if t.device.type == "cpu"),
                    candidates={k: v.shape[1] for k, v in self.options.items()},
                    streaming=self.transfers.copy is not None,
                    double_buffer_bytes=2*self.transfers.capacity if self.transfers.copy is not None else 0)
