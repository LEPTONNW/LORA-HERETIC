# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local-Hessian NVFP4 expert refinement in the Qwen4 Safetensors byte layout.

Each 16-column Gram matrix measures the output error of that part of a row.
This approximation discards cross-block terms, so whole-model validation is
still needed. Search a small neighborhood and two peak-based anchors instead
of materializing all 126 positive E4M3 possibilities for the model.
"""
from __future__ import annotations

from functools import lru_cache

import torch

_F8 = torch.float8_e4m3fn
_VALUES = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)
_OFFSETS = (-4, -2, -1, 0, 1, 2, 4)
_SEARCH_BLOCKS = 32768
_DECODE_BLOCKS = 524288


@torch.no_grad()
def accumulate_(gram, inputs):
    """Add unnormalized XᵀX to one expert's [columns/16,16,16] accumulator."""
    if (inputs.ndim != 2 or not inputs.is_floating_point() or not inputs.shape[1] or inputs.shape[1] % 16
            or gram.shape != (inputs.shape[1] // 16, 16, 16)
            or gram.device != inputs.device or gram.dtype != torch.float32):
        raise ValueError("Expected expert inputs [tokens,C] and FP32 Gram [C/16,16,16]")
    with torch.autocast(device_type=inputs.device.type, enabled=False):
        for chunk in inputs.split(4096):
            if len(chunk):
                x = chunk.float().unflatten(-1, (-1, 16)).transpose(0, 1)
                gram.baddbmm_(x.transpose(1, 2), x)
    return gram


def _shape(packed, scales, global_scale):
    if packed.ndim != 3 or packed.dtype != torch.uint8 or packed.shape[-1] % 8:
        raise ValueError("Expected packed uint8 experts [E,R,C/2] in complete NVFP4 blocks")
    e, r, b = packed.shape
    if (min(e, r, b) < 1 or scales.shape != (e, r, b // 8) or scales.dtype != _F8
            or global_scale.shape != (e,) or global_scale.dtype != torch.float32
            or scales.device != packed.device or global_scale.device != packed.device):
        raise ValueError("Expected E4M3 scales [E,R,C/16] and FP32 globals [E] on the packed device")
    return e, r, b // 8


def _tiles(experts, rows, blocks, limit):
    # Keep enough rows per expert to amortize the batched 16x16 multiply.
    ne = max(1, min(experts, limit // (blocks * min(rows, 32))))
    nr = max(1, limit // (ne * blocks))
    for e in range(0, experts, ne):
        for r in range(0, rows, nr):
            yield slice(e, e + ne), slice(r, r + nr)


def _codes(packed):
    return torch.stack((packed & 15, packed >> 4), -1).reshape(*packed.shape[:-1], -1, 16)


@lru_cache(maxsize=8)
def _pairs(device):
    # One lookup per byte avoids allocating two full-size index tensors.
    table = [(_VALUES[k & 15], _VALUES[k >> 4]) for k in range(256)]
    return torch.tensor(table, device=device, dtype=torch.float32)


def _round(z):
    # Dyadic E2M1 spacing 0.5, 1, 2. The even offsets preserve tie-to-even
    # rounding at every midpoint, exactly as in qwen4_pack.pack.
    x = z.abs().clamp_max_(6.)
    code = torch.where(x <= 2, (x * 2).round(),
                       torch.where(x <= 4, x.round() + 2, (x * .5).round() + 4))
    return code.byte() | ((z < 0).byte() << 3)


def unpack(packed, scales, global_scale):
    """Decode low nibble first, multiplying local then global scales before BF16."""
    shape = _shape(packed, scales, global_scale)
    pairs = _pairs(packed.device)
    result = torch.empty((*shape[:2], shape[2] * 16), device=packed.device, dtype=torch.bfloat16)
    for e, r in _tiles(*shape, _DECODE_BLOCKS):
        local = scales[e, r]
        values = pairs[packed[e, r].int()].reshape(*local.shape, 16)
        values.mul_(local.float()[..., None])
        result[e, r].copy_(values.flatten(-2).mul_(global_scale[e, None, None]))
        del values
    return result


def _error(delta, gram):
    # [expert, column block, row, candidate, lane]. Sharing the Gram across
    # rows/candidates avoids a repeated 16x16 matrix per quantized block.
    d = delta.flatten(2, 3)
    return ((d @ gram) * d).sum(-1).reshape(delta.shape[:-1])


def _search(weight, packed, scales, global_scale, gram, lut, offsets):
    w = weight.unflatten(-1, (-1, 16)).transpose(1, 2).float()
    old = scales.view(torch.uint8).transpose(1, 2)[..., None]
    g = global_scale[:, None, None, None]
    peak = w.abs().amax(-1, keepdim=True)
    anchors = torch.cat((peak / (6 * g), peak / (4 * g)), -1)
    anchors = anchors.clamp_max_(448).to(_F8).view(torch.uint8)
    nearby = (old.to(torch.int16) + offsets).clamp_(1, 126).byte()
    candidates = torch.cat((nearby, anchors), -1)
    divisor = candidates.view(_F8).float() * g
    z = w.unsqueeze(-2) / torch.where(divisor > 0, divisor, 1.)[..., None]
    # Keep the original bytes as candidate zero even if re-rounding with the
    # same scale would change some codes after a KL scale update.
    codes = torch.cat((_codes(packed).transpose(1, 2).unsqueeze(-2), _round(z)), -2)
    del z
    bits = torch.cat((old, candidates), -1)
    values = lut[codes.int()] * bits.view(_F8).float()[..., None] * g[..., None]
    losses = _error(values.bfloat16().float() - w.unsqueeze(-2), gram)
    best, index = losses.min(-1, keepdim=True)
    lane = index.unsqueeze(-1).expand(*index.shape, 16)
    # Also check the unrounded reconstruction. Zero Hessians, non-finite
    # candidates and ties always preserve the exact incumbent payload.
    pair = torch.cat((values[..., :1, :], values.gather(-2, lane)), -2)
    before, after = _error(pair - w.unsqueeze(-2), gram).split(1, dim=-1)
    accept = ((best < losses[..., :1]) & (best >= 0) & (after <= before)
              & (after >= 0) & torch.isfinite(after))
    index = torch.where(accept, index, 0)
    selected = codes.gather(-2, index[..., None].expand_as(lane)).squeeze(-2)
    data = selected[..., ::2] | (selected[..., 1::2] << 4)
    return data.transpose(1, 2).flatten(-2), bits.gather(-1, index).squeeze(-1).transpose(1, 2)


@torch.no_grad()
def optimize(weight, packed, scales, global_scale, hessian):
    """Return new packed bytes and E4M3 scales, keeping expert globals fixed.

    Inputs are BF16 source weights [E,R,C], uint8 codes [E,R,C/2], E4M3
    scales [E,R,C/16], FP32 globals [E] and FP32 XᵀX [E,C/16,16,16].
    """
    e, rows, blocks = _shape(packed, scales, global_scale)
    if (weight.shape != (e, rows, blocks * 16) or weight.dtype != torch.bfloat16
            or hessian.shape != (e, blocks, 16, 16) or hessian.dtype != torch.float32
            or weight.device != packed.device or hessian.device != packed.device):
        raise ValueError("Invalid BF16 expert or FP32 local Hessian layout")
    lo, hi = weight.aminmax()
    valid = (torch.isfinite(lo) & torch.isfinite(hi)
             & torch.isfinite(global_scale).all() & (global_scale > 0).all()
             & (scales.view(torch.uint8).amax() <= 126)
             & torch.isfinite(hessian).all())
    if not valid:
        raise ValueError("Invalid NVFP4 expert weight, scale or local Hessian")
    lut = torch.tensor(_VALUES, device=packed.device, dtype=torch.float32)
    offsets = torch.tensor(_OFFSETS, device=packed.device, dtype=torch.int16)
    out = torch.empty_like(packed)
    bits = torch.empty_like(scales, dtype=torch.uint8)
    with torch.autocast(device_type=packed.device.type, enabled=False):
        for i, j in _tiles(e, rows, blocks, _SEARCH_BLOCKS):
            out[i, j], bits[i, j] = _search(
                weight[i, j], packed[i, j], scales[i, j], global_scale[i], hessian[i], lut, offsets)
    return out, bits.view(_F8)
