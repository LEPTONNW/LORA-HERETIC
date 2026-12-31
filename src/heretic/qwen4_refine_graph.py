# SPDX-License-Identifier: AGPL-3.0-or-later
"""Qwen4 W4A16 teacher/student passes. Only one decoder page needs VRAM."""
from __future__ import annotations

from contextlib import contextmanager
from types import MethodType

import torch
from torch.nn import functional as F

from . import disk_guard, qwen4_hessian as local
from .quant_portable_bench import _weights
from .qwen4_stream import forward_layer


def _scale_grad(y, gain):
    # We already decoded W using this gain. Keep the exact rounded BF16 forward.
    # Straight-through derivative d(Wx)/dg = (Wx)/g, holding the FP4 codes fixed.
    if gain is None:
        return y
    return y + (y.detach().float() * ((gain - gain.detach()) / gain.detach())).to(y.dtype)


def _moe(module, hidden_states, top_k_index, top_k_weights, *, grams=None, gains=None):
    """Match the order of observed_forward, including ignored sentinel expert IDs."""
    x = hidden_states
    out = torch.zeros_like(x)
    routes = top_k_index.T.contiguous().flatten()
    order = routes.argsort(stable=True)
    counts = torch.bincount(routes, minlength=module.num_experts).tolist()
    slots = order // len(x)
    rows = order % len(x)
    routing = top_k_weights[rows, slots, None]
    # Unbind once, avoiding an [experts,3] scatter for every scalar adjoint.
    slopes = gains.T.unbind() if gains is not None else None
    for j, (ids, w) in enumerate(zip(rows.split(counts), routing.split(counts))):
        if j >= module.num_experts or not ids.numel():
            continue
        a = x[ids]
        gate, up = F.linear(a, module.gate_up_proj[j]).chunk(2,-1)
        if slopes is not None:
            gate = _scale_grad(gate, slopes[j][0])
            up = _scale_grad(up, slopes[j][1])
        z = module.act_fn(gate) * up
        if grams is not None:
            local.accumulate_(grams[0][j], a)
            local.accumulate_(grams[1][j], z)
        down = F.linear(z, module.down_proj[j])
        if slopes is not None:
            down = _scale_grad(down, slopes[j][2])
        out.index_add_(0, ids, (down*w).to(out.dtype))
    return out


def _logits_kl(runtime, head, ref, prediction, total):
    """Full-vocabulary KL(target || student) and its VJP, bounded vocabulary tiles."""
    delta = torch.empty_like(prediction)
    loss = torch.zeros((), device=ref.device, dtype=torch.float64)
    n = max(1, (12 << 20) // len(head))
    for off in range(0, len(ref), n):
        sl = slice(off, off+n)
        p = runtime.project(ref[sl],weight=head).float().log_softmax(-1)
        with torch.enable_grad():
            tile = prediction[sl].detach().requires_grad_(True)
            q = runtime.project(tile,weight=head).float().log_softmax(-1)
            value = (p.exp()*(p-q).masked_fill(p.isneginf(), 0)).sum()/total
            delta[sl], = torch.autograd.grad(value, tile)
        loss.add_(value.detach())
    if not torch.isfinite(loss) or not torch.isfinite(delta).all():
        raise ValueError("Invalid W4A16 KL loss or gradients")
    return float(loss), delta


class Graph:
    def __init__(self, runtime, experts, job, ple_scale):
        self.rt, self.experts, self.job = runtime, experts, job
        self.ple_scale = float(ple_scale)
        self.device = runtime.device
        self.shape = experts.shape
        if len(runtime.blocks) != self.shape.layers:
            raise ValueError("Wrong number of Qwen4 decoder blocks")

    def lookup(self, x):
        # Same immutable FP8 PLE as table_scale/write_shard. Only touch indexed rows.
        z = (x.float()/self.ple_scale).clamp_(-448,448).to(torch.float8_e4m3fn)
        return (z.float()*self.ple_scale).bfloat16()

    @contextmanager
    def layer(self, i, *, slot=None, gains=None, grams=None, backward=False):
        rt = self.rt
        disk_guard.check(self.job.folder)
        layer = rt.blocks[i]
        moe = layer.mlp.experts
        old = vars(moe).get("forward")
        decode = self.experts.decoder(i,slot,gains) if gains is not None else None

        def run(module, *args, **kwargs):
            return _moe(module, *args, **kwargs, grams=grams,
                        gains=gains if backward else None)

        moe.forward = MethodType(run,moe)
        try:
            with _weights(rt,decode,self.lookup if decode is not None else None), rt._page(layer):
                yield layer
        finally:
            if old is None:
                del moe.forward
            else:
                moe.forward = old

    def inputs(self, batches):
        return [(ids.to(self.device), mask.long().to(self.device),
                 ((mask.long().cumsum(-1)-1).clamp_min_(0)).to(self.device))
                for ids,mask in batches]

    def start(self, batches):
        embed = self.rt.weight(self.rt.embedding)
        return [embed[ids].repeat(1,1,self.rt.config.hc_count).cpu() for ids,_,_ in batches]

    def forward(self, layer, x, batch):
        ids,mask,pos = batch
        return forward_layer(self.rt.model,layer,x,{"input_ids":ids},mask,pos)

    def advance(self, layer, hidden, batches):
        for j,batch in enumerate(batches):
            hidden[j] = self.forward(layer,hidden[j].to(self.device),batch).cpu()

    @torch.no_grad()
    def gradient(self, ids, slot, gains, total):
        """Accumulate many windows per disk sweep, replay each student block for the VJP."""
        inputs = self.inputs([(x, torch.ones_like(x)) for x in ids.split(2)])
        teacher = self.start(inputs)
        student = teacher.copy()
        tape = []
        for i in range(self.shape.layers):
            with self.layer(i) as layer:
                self.advance(layer,teacher,inputs)
            tape.append(student.copy())
            with self.layer(i,slot=slot,gains=gains[i]) as layer:
                self.advance(layer,student,inputs)
        gradients = []
        loss = 0.
        rt = self.rt
        with rt._page(None):
            head = rt.weight(rt.head)
            mix = rt.model.hyper_connection_mixer
            for ref, cur in zip(teacher,student,strict=True):
                target = mix(ref.to(self.device)).flatten(0,1)
                with torch.enable_grad():
                    leaf = cur.to(self.device).requires_grad_(True)
                    pred = mix(leaf).flatten(0,1)
                value, dx = _logits_kl(rt,head,target,pred.detach(),total)
                loss += value
                gradients.append(torch.autograd.grad(pred,leaf,dx)[0].cpu())
            del head
        del teacher,student
        result = torch.zeros_like(gains)
        for i in reversed(range(self.shape.layers)):
            states = tape.pop()
            page_gain = gains[i].detach().requires_grad_(True)
            with self.layer(i,slot=slot,gains=page_gain,backward=True) as layer:
                for j,batch in enumerate(inputs):
                    with torch.enable_grad():
                        x = states[j].to(self.device).requires_grad_(True)
                        y = self.forward(layer,x,batch)
                        dh,dg = torch.autograd.grad(y,(x,page_gain),gradients[j].to(self.device))
                    result[i].add_(dg)
                    gradients[j] = dh.cpu()
                    del dh, dg, x, y
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite expert adjoint")
        return loss,result

    @torch.no_grad()
    def hessian_layer(self, i, hidden, batches, *, slot, target, gains):
        # Collect separate input covariances from actually routed teacher rows.
        shape = self.shape
        grams = tuple(torch.zeros((shape.experts, cols//16,16,16),device=self.device)
                      for cols in (shape.hidden,shape.inter))
        with self.layer(i,grams=grams) as layer:
            self.advance(layer,hidden,batches)
            return self.experts.search(i,layer,grams,slot,target,gains[i])
