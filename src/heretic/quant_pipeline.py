# SPDX-License-Identifier: AGPL-3.0-or-later
"""One-layer lookahead and bounded CUDA lanes for full-model KL."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch

from .quant_sampling import GIB, MIB, device_room, host_room


def resident_layers(model, lanes=1):
    """Bound retained KL inputs independently of the number of Gumbel draws."""
    if model.device.type != "cuda" or model.safe:
        return 0
    # Vocabulary scratch is shared. Each additional lane has its own
    # interpolated matrices, temporary gradients and attention workspace.
    reserve = (16 + 4*(lanes-1))*GIB + model.ref.nbytes
    room = max(0, device_room(model.device) - reserve)
    return room // max(1, lanes * model.x.nbytes)


class Transfers:
    """A single producer owns the pinned ring. Refill only after the DMA event."""

    def __init__(self, device, lanes, tile=32*MIB):
        self.device = device
        self.count = lanes
        self.streams = []
        self.pool = None
        self.decoder = None
        self.tile = tile

    def __enter__(self):
        if self.device.type == "cuda":
            from .bf16_codec import DecodePipeline
            self.decoder = DecodePipeline()
            self.main = torch.cuda.current_stream(self.device)
            self.streams = [torch.cuda.Stream(device=self.device) for _ in range(self.count)]
            self.copy = torch.cuda.Stream(device=self.device)
            self.slots = [torch.empty(self.tile,dtype=torch.uint8,pin_memory=True) for _ in range(2)]
            self.busy = [None,None]
            self.index = 0
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rco-prefetch")
        return self

    def __exit__(self, *exc):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.copy.synchronize()
            for stream in self.streams:
                stream.synchronize()
            self.slots.clear()
            self.decoder = None

    def upload(self, host):
        if host.device.type != "cpu":
            raise ValueError("RCO staging expects CPU tensors")
        if self.pool is None:
            return host
        dst = torch.empty(host.shape, dtype=host.dtype, device=self.device)
        data = host.contiguous().reshape(-1).view(torch.uint8)
        target = dst.reshape(-1).view(torch.uint8)
        for start in range(0,len(data),self.tile):
            slot = self.index
            self.index ^= 1
            if self.busy[slot] is not None:
                self.busy[slot].synchronize()
            fragment = data[start:start+self.tile]
            pinned = self.slots[slot][:len(fragment)]
            pinned.copy_(fragment)
            target[start:start+len(fragment)].copy_(pinned, non_blocking=True)
            self.busy[slot] = self.copy.record_event()
        return dst

    def upload_packed(self, item):
        """Reuse the existing two pinned slots on the lookahead copy stream."""
        from .bf16_codec import restore_into

        result = torch.empty(item.shape, device=self.device, dtype=torch.bfloat16)
        flat = result.view(-1)
        for offset, part in item.chunks():
            dst = flat[offset:offset + part.numel()]
            if self.pool is None or part.nbytes > self.tile:
                restore_into(part, dst)
                continue
            slot = self.index
            self.index ^= 1
            if self.busy[slot] is not None:
                self.busy[slot].synchronize()
            pinned = self.slots[slot][:part.nbytes]
            pinned.copy_(part.data)
            try:
                if self.decoder is None:
                    restore_into(part, dst, staged=pinned)
                else:
                    restore_into(part, dst, staged=pinned, pipeline=self.decoder)
            finally:
                # Even on a failed decode a DMA may still reference the slot.
                self.busy[slot] = self.copy.record_event()
        return result

    @torch.no_grad()
    def _fetch(self, load, i):
        with torch.cuda.device(self.device), torch.cuda.stream(self.copy):
            result = load(i, self.upload)
            return result, self.copy.record_event()

    def layers(self, indices, load):
        if self.pool is None:
            for i in indices:
                yield i, load(i, self.upload)
            return
        it = iter(indices)
        i = next(it, None)
        if i is None:
            return
        pending = self.pool.submit(self._fetch,load,i)
        while pending is not None:
            data, done = pending.result()
            self.main.wait_event(done)
            following = next(it,None)
            pending = self.pool.submit(self._fetch,load,following) if following is not None else None
            # Keep the current payload alive until all consumers finish. The
            # next layer can be decoded and copied during that entire interval.
            yield i, data
            for stream in self.streams:
                stream.synchronize()
            del data
            i = following

    @contextmanager
    def lane(self, idx):
        if not self.streams:
            yield
            return
        stream = self.streams[idx]
        stream.wait_stream(self.main)
        with torch.cuda.stream(stream):
            yield

    def join(self):
        for stream in self.streams:
            self.main.wait_stream(stream)


class Pressure(MemoryError):
    """No room for speculative parallel work. Retry the same draws in order."""


def recoverable(exc):
    if isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError)):
        return True
    message = str(exc).lower()
    return any(sig in message for sig in ("out of memory", "not enough memory",
                                          "can't allocate memory", "failed to allocate memory"))


def release(model):
    import gc
    from .bf16_cache import release as release_weights
    release_weights()
    model.safe = True
    gc.collect()
    if model.device.type == "cuda":
        torch.cuda.empty_cache()


def run_draws(model, choices, width, prefetch):
    """No optimizer mutations here. A failed wave can be retried verbatim."""
    output = {}
    unique = {tuple(map(int,c)): c for c in choices}
    pending = list(unique)
    retry = False
    used = 1
    while pending:
        keys = pending[:width]
        batch = [unique[k] for k in keys]
        if prefetch:
            try:
                results = evaluate(model,batch)
            except (MemoryError,RuntimeError) as exc:
                if not recoverable(exc):
                    raise
                results = None
            if results is None:
                print("RCO · KL · memory pressure · retrying the same samples sequentially",flush=True)
                release(model)
                retry, width, prefetch = True, 1, False
                continue
        else:
            results = [model(c) for c in batch]
        used = max(used,len(keys) if prefetch else 1)
        output.update(zip(keys,results,strict=True))
        del pending[:len(keys)]
    return ([output[tuple(map(int,c))] for c in choices],
            dict(unique_draws=len(unique),parallel=used,prefetch=prefetch,retry=retry))


@torch.no_grad()
def evaluate(model, choices, *, check_memory=True):
    """Shared immutable endpoints, private streams, hidden states and gate gradients."""
    from .quant_kl import kl_adjoint
    from .quant_resume import progress

    n = len(choices)
    device = model.device
    incoming = {}
    gates = [torch.as_tensor(c,dtype=torch.float32,device=device) for c in choices]
    layers = range(model.first,model.cfg.num_hidden_layers)
    resident = resident_layers(model, n)
    current = [model.x]*n
    with Transfers(device,n) as pipe:
        def forward(i, upload):
            return model.read_layer(i, choices, upload=upload)

        for i, payload in pipe.layers(layers,forward):
            progress(layer=["FWD", i+1-model.first, len(layers)])
            keep = i-model.first < resident
            if not keep and check_memory and n > 1 and host_room() < n*model.x.numel()*model.x.element_size():
                raise Pressure("Insufficient RAM for parallel KL histories")
            outputs = []
            for j,x in enumerate(current):
                with pipe.lane(j):
                    outputs.append(model.layer(i,x,gates[j],prepared=payload,choice=choices[j]))
            # The device copy of each input is still alive until its lane finishes.
            # The first layer input is identical for every draw.
            if keep:
                incoming[i] = current
            elif i == model.first:
                incoming[i] = [current[0].cpu()]*n
            else:
                incoming[i] = [v.cpu() for v in current]
            pipe.join()
            current = outputs
            del x, payload, outputs

        # Serialize the vocabulary-sized scratch space. It can exceed 1 GiB.
        values, adjoints = [], []
        for x in current:
            value, seed = kl_adjoint(model.norm(x[model.used]),model.head,model.cap,model.ref)
            with torch.enable_grad():
                hidden = x.detach().requires_grad_(True)
                dx, = torch.autograd.grad(model.norm(hidden[model.used]),hidden,seed)
            values.append(value)
            adjoints.append(dx)
        del x, hidden, current
        grads = [torch.zeros_like(gate) for gate in gates]
        for gate in gates:
            gate.requires_grad_(True)

        def backward(i, upload):
            weights = model.read_layer(i, choices, backward=True, upload=upload)
            saved = incoming.pop(i)
            if saved[0].is_cuda:
                inputs = saved
            else:
                inputs = [upload(saved[0])]*n if i == model.first else [upload(v) for v in saved]
            return weights, inputs

        for i, payload in pipe.layers(reversed(layers),backward):
            progress(layer=["BWD", model.cfg.num_hidden_layers-i, len(layers)])
            if i % 10 == 0:
                print(f"RCO · KL backward · layer {i+1}/{model.cfg.num_hidden_layers} · {n} lane(s)",flush=True)
            weights, inputs = payload
            previous = []
            for j in range(n):
                with pipe.lane(j), torch.enable_grad():
                    previous.append(model._backward_layer(i,inputs[j],gates[j],adjoints[j],grads[j],
                                                          prepared=weights))
            pipe.join()
            # Do not let the allocator reuse the original default-stream adjoints
            # before the lane reads complete.
            adjoints = previous
            del weights, inputs, payload, previous
    return [(v,g.cpu()) for v,g in zip(values,grads,strict=True)]
