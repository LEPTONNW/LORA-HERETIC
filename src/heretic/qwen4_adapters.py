# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only FP32 LoRA copies scoped to a single BF16 scoring pass."""

from contextlib import contextmanager

import torch
from torch import nn

from .layer_cache import MIB
from .memory_tiers import try_buffer
from .utils import print


class _Factors:
    """One contiguous allocation per distinct group, no dtype conversion."""

    def __init__(self, sources, flat):
        self.sources = sources
        self.versions = tuple(p._version for p in sources)
        self.flat = flat
        self.sizes = [p.numel() for p in sources]
        self.resident = self._views(flat) if flat.is_cuda else None

    def _views(self, flat):
        return tuple(nn.Parameter(v.view_as(p), requires_grad=p.requires_grad)
                     for v, p in zip(flat.split(self.sizes), self.sources, strict=True))

    def get(self, group):
        if torch.is_grad_enabled() or group.cache.safe_mode:
            return None
        if any(a.weight is not p or p._version != version for a, p, version in
               zip(group.adapters, self.sources, self.versions, strict=True)):
            return None
        if self.resident is not None:
            return self.resident
        return self._views(self.flat.to(group.device, non_blocking=True))


def _pack(group, gpu_room, ram_room, zeros):
    sources = tuple(a.weight for a in group.adapters)
    if not sources or any(p.device.type != "cpu" or p.dtype != torch.float32
                          or not p.is_contiguous() or p.is_inference() for p in sources):
        return 0, 0
    # Share only byte-identical positive-zero slabs. Even -0.0 is preserved.
    layout = tuple(p.shape for p in sources)
    zero = not any(p.detach().view(torch.uint8).numpy().any() for p in sources)
    if zero and layout in zeros:
        group.trial_factors = _Factors(sources, zeros[layout])
        return 0, 0
    size = sum(p.nbytes for p in sources)
    if size > max(gpu_room, ram_room):
        return 0, 0

    def copy(device, pinned=False):
        buf = torch.empty(size // 4, dtype=torch.float32, device=device, pin_memory=pinned)
        offset = 0
        for p in sources:
            buf[offset:offset+p.numel()].copy_(p.detach().view(-1))
            offset += p.numel()
        return buf

    flat = None
    if size <= gpu_room and group.device.type == "cuda":
        flat = try_buffer(lambda: copy(group.device))
    if flat is None and size <= ram_room:
        flat = try_buffer(lambda: copy("cpu", pinned=True))
    if flat is None:
        return 0, 0
    if zero:
        zeros[layout] = flat
    group.trial_factors = _Factors(sources, flat)
    return (size, 0) if flat.is_cuda else (0, size)


@contextmanager
def trial_adapters(stream):
    """Install only after modification. Calibration, training and export stay live."""
    if (stream is None or not stream.qwen4 or stream.trial_engine is not None
            or stream.cache.safe_mode or stream.net.training
            or any(g.depth or g.trial_factors is not None for g in stream.layers)):
        yield
        return
    cache, pool = stream.cache, stream.expert_pool

    def clear():
        for group in stream.layers:
            group.trial_factors = None
        stream._kl_prefix = None

    gpu = host = 0
    # Reuse existing FP32 values. A full VRAM budget falls back to at most
    # one contiguous pinned copy per changed layer, then to ordinary leases.
    zeros = {}
    try:
        gpu_room = min(128 * MIB, pool.room(True))
        ram_room = min(64 * MIB, pool.room(False))
        for group in stream.layers:
            dev, cpu = _pack(group, gpu_room - gpu, ram_room - host, zeros)
            gpu += dev
            host += cpu
        zeros.clear()
        cache.release_trial_buffers = clear
        count = sum(g.trial_factors is not None for g in stream.layers)
        print(f"* Qwen4 FP32 trial adapters · {count}/{len(stream.layers)} layers · "
              f"VRAM {gpu/MIB:.1f} MiB · pinned {host/MIB:.1f} MiB")
        yield
    finally:
        cache.release_trial_buffers = None
        for group in stream.layers:
            group.trial_factors = None
