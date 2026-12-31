# SPDX-License-Identifier: AGPL-3.0-or-later
"""Packed K/V storage for the Transformers chat child. Attention still runs in BF16."""
from __future__ import annotations

from functools import lru_cache

import torch
from transformers import DynamicCache


@lru_cache(maxsize=4)
def _tables(device):
    levels = [0., .5, 1., 1.5, 2., 3., 4., 6.]
    return (torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.], device=device, dtype=torch.float32),
            torch.tensor(levels + [-x for x in levels], device=device, dtype=torch.float32))


def pack(x, mode):
    """One independent byte row per batch/head/token. Appends never rescale old tokens."""
    d = x.shape[-1]
    if d % 32 or mode not in ("Q8", "NVFP4"):
        raise ValueError(f"Unsupported KV layout: {mode} / {d}")
    if mode == "Q8":
        # Signed INT8 with one FP16 scale for 32 channels.
        blocks = x.float().unflatten(-1, (-1, 32))
        scale = (blocks.abs().amax(-1) / 127).clamp(2**-24, 65504).half()
        codes = (blocks / scale.float().unsqueeze(-1)).round().clamp_(-127, 127)
        return torch.cat((codes.flatten(-2).to(torch.int8).view(torch.uint8),
                          scale.contiguous().view(torch.uint8)), dim=-1)

    # E2M1 pairs, E4M3 scales per 16 channels, FP32 global scale per token/head.
    blocks = x.float().unflatten(-1, (-1, 16))
    peaks = blocks.abs().amax(-1)
    scale = (peaks.amax(-1, keepdim=True) / (6 * 448)).clamp_min_(torch.finfo(torch.float32).tiny)
    local = (peaks / (6 * scale)).clamp_max_(448).to(torch.float8_e4m3fn)
    divisor = local.float() * scale
    z = blocks / torch.where(divisor > 0, divisor, 1.).unsqueeze(-1)
    a = z.abs().contiguous()
    code = torch.bucketize(a, _tables(x.device)[0], out_int32=True).to(torch.uint8)
    # At a midpoint choose the even E2M1 code, matching the weight packer.
    code += ((a == .75) | (a == 1.75) | (a == 3.5)).to(torch.uint8)
    code |= (z < 0).to(torch.uint8) << 3
    code = code.flatten(-2)
    return torch.cat((code[..., ::2] | (code[..., 1::2] << 4),
                      local.view(torch.uint8), scale.contiguous().view(torch.uint8)), dim=-1)


def _restore_chunk(rows, mode, d):
    if mode == "Q8":
        codes = rows[..., :d].view(torch.int8).unflatten(-1, (-1, 32))
        scales = rows[..., d:].view(torch.float16).float()
        return (codes * scales.unsqueeze(-1)).flatten(-2)
    packed = rows[..., :d//2]
    global_bytes = rows[..., -4:]
    if d % 64:
        # An odd number of 32-channel blocks places the FP32 scale two bytes off alignment.
        global_bytes = global_bytes.clone(memory_format=torch.contiguous_format)
    scales = rows[..., d//2:-4].view(torch.float8_e4m3fn).float() * global_bytes.view(torch.float32)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(*rows.shape[:-1], -1, 16)
    levels = _tables(rows.device)[1]
    return (levels[codes.int()] * scales.unsqueeze(-1)).flatten(-2)


def restore(rows, mode, current):
    """Restore only this layer's past. Keep the current prefill span at its input precision."""
    past = rows.size(-2) - current.size(-2)
    if not past:
        return current
    d = current.size(-1)
    out = current.new_empty((*rows.shape[:-1], d))
    # Bound scratch space independently of the selected context length.
    step = max(1, 4_194_304 // (current.size(0) * current.size(1) * d))
    for start in range(0, past, step):
        stop = min(past, start + step)
        out[..., start:stop, :].copy_(_restore_chunk(rows[..., start:stop, :], mode, d))
    out[..., past:, :].copy_(current)
    return out


class PackedChatCache(DynamicCache):
    """Keep native sliding windows, QSA indexer, convolution and recurrent state semantics."""

    def __init__(self, config, mode):
        if mode not in ("Q8", "NVFP4"):
            raise ValueError(f"Unsupported packed KV cache: {mode}")
        super().__init__(config=config)
        self.mode = mode

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        keys, values = super().update(pack(key_states, self.mode), pack(value_states, self.mode),
                                      layer_idx, *args, **kwargs)
        return restore(keys, self.mode, key_states), restore(values, self.mode, value_states)
