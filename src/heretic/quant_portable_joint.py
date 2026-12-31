# SPDX-License-Identifier: AGPL-3.0-or-later
"""Guarded, bounded GGML row proposals. The caller validates model outputs before commit."""
from __future__ import annotations

from dataclasses import replace
import heapq
import math
import re

import numpy as np
import torch

from . import quant_portable_encode as codec
from . import quant_portable_gguf as layout
from .quant_block import Packed, SCALES, lion_step
from .quant_block_guard import CODE_LIMIT, SCALE_STEPS, trim_rows
from .quant_codes import read_ids, write_ids
from .quant_high import TAIL, TAIL_LR
from .quant_joint import _gradient, choose_rows

# Even if every expert benefits, bound the candidate payload retained by the
# controller. Each entry is an entire packed GGML row, never a view of a tile.
_MAX_PATCH = 8 << 20
_EXTRA_SCALES = {"Q3_K": (-2,), "Q5_K": (0, 2)}
_CODE_TYPES = ("IQ2_S", "IQ3_S")


def _scale(packed, gain):
    if packed.kind.name in SCALES:
        return packed.scaled(gain)
    # Q3_K and Q5_K can occur in the portable grid, outside the legacy grid.
    data = packed.data.copy()
    for offset in _EXTRA_SCALES[packed.kind.name]:
        j = offset % data.shape[-1]
        fp16 = data[..., j:j+2].view("<f2")[..., 0]
        fp16[:] = fp16.astype(np.float32) * gain.cpu().numpy()
        if not np.isfinite(fp16).all():
            raise ValueError("Nonfinite portable K scale")
    return replace(packed, data=data)


def _two_steps(packed, weight, before, h, z, rate):
    # Analytic derivatives of quant_joint._loss with respect to each GGML
    # block's shared multiplier. Round the candidate through its actual bytes.
    gain = torch.ones(packed.data.shape[:2], device=before.device)
    params, moments = {"gain":gain}, {"gain":torch.zeros_like(gain)}
    base = before.reshape(*gain.shape, packed.width)
    for step in range(SCALE_STEPS):
        diff = (base*gain[..., None]).reshape_as(weight) - weight
        grad = _gradient(diff, h, z)
        gain.grad = (base*grad.reshape_as(base)).sum(-1)
        lion_step(params, moments, rate*(1-.75*step/max(1, SCALE_STEPS-1)))
    return _scale(packed, gain)


def _codes(weight, scaled, inputs, mode, seed):
    fmt = scaled.kind
    data = codec.encode(weight, inputs, fmt, mode, seed)
    size = scaled.data.shape[-1]
    # Only take IQ index proposals. Preserve signs, subscales, reserved bits
    # and every other field from the original or validated scale-only row.
    new = scaled.data.copy()
    ids = read_ids(data.reshape(-1, size), fmt.name)
    write_ids(new.reshape(-1, size), fmt.name, ids)
    return replace(scaled, data=new)


def _trial(weight, base, activation, inputs, mode, seed, rate, *, codes=True):
    h, z, valid = activation
    reference = base.materialize(weight.device).float()
    scaled = _two_steps(base, weight, reference, h, z, rate)
    decoded = scaled.materialize(weight.device).float()
    keep, first, best = choose_rows(weight, reference, decoded, h, z, valid)
    mask = keep.cpu().numpy()
    scaled.data[~mask] = base.data[~mask]
    costs = np.zeros(len(weight), dtype=np.int64)
    if not codes or base.kind.name not in _CODE_TYPES:
        return scaled.data, (first-best).cpu().numpy(), costs
    # Compare codes against the best *validated* scales, so either accepted
    # path strictly improves both quantities relative to the original.
    incumbent = torch.where(keep[:,None], decoded, reference)
    proposed = _codes(weight, scaled, inputs, mode, seed)
    decoded = proposed.materialize(weight.device).float()
    keep, _, final = choose_rows(weight, incumbent, decoded, h, z, valid)
    mask = keep.cpu().numpy()
    proposed.data[~mask] = scaled.data[~mask]
    size = base.data.shape[-1]
    def indices(data):
        return read_ids(data.reshape(-1, size), base.kind.name)
    changed = indices(proposed.data) != indices(base.data)
    costs = changed.reshape(len(weight), -1).sum(1)
    benefits = (best-final).cpu().numpy()
    # Each tile belongs to just one expert. Rounding down on every tile also
    # enforces the 2% cap independently for each matrix in a stacked tensor.
    trim_rows(scaled.data, proposed.data, costs, benefits, changed.size*CODE_LIMIT//100)
    return proposed.data, (first-best).cpu().numpy() + np.where(costs, benefits, 0.), costs


@torch.no_grad()
def propose(model, key, info, tensor, inputs, mode, step, device, *, scale_steps=SCALE_STEPS):
    """Return sparse row patches, or None when there is no measured improvement."""
    kind = tensor.tensor_type
    if scale_steps < SCALE_STEPS or scale_steps % SCALE_STEPS:
        raise ValueError("Scale optimization requires complete two-step groups")
    original = getattr(model, "original_names", {}).get(key, key)
    if (kind.name not in SCALES and kind.name not in _EXTRA_SCALES
            or not layout.quantizable(original, info)
            or "ngram" in original or "per_layer_token_embd" in original):
        return None, dict(skipped="fixed layout")
    if inputs is None:
        return None, dict(skipped="no calibration")
    device = torch.device(device)
    h, z, valid = inputs
    rows, cols = math.prod(info.shape[:-1]), info.shape[-1]
    if (h.shape != (cols,) or z.shape[1:] != (cols,) or valid.shape[1:] != (cols,)
            or not len(z) or not len(valid)):
        return None, dict(skipped="missing aligned training or validation rows")
    activation = tuple(t.detach().to(device=device,dtype=torch.float32) for t in inputs)
    if not all(torch.isfinite(t).all() for t in activation) or (activation[0] < 0).any():
        raise ValueError("Invalid portable calibration inputs")
    sizes = layout.converter()[0].GGML_QUANT_SIZES
    width, size = sizes[kind]
    if (tensor.data.dtype != np.uint8 or cols % width or tensor.n_elements != rows*cols
            or not tensor.data.flags.c_contiguous or tensor.data.nbytes != rows*cols//width*size):
        raise ValueError(f"Unexpected packed layout for {key}")
    raw = tensor.data.reshape(rows, cols//width, size)
    limit = max(1, min(32768, _MAX_PATCH // (cols//width*size)))
    tile = min(512, max(1, (1<<19)//cols))
    layer = re.search(r"(?:^|\.)(?:blk|layers|blocks|h)\.(\d+)\.", original)
    count = getattr(model, "block_count", None)
    late = bool(layer and isinstance(count, int) and int(layer.group(1)) >= count-TAIL)
    rate = .003 * (TAIL_LR if late else 1.)
    top, offset = [], 0
    for matrix in layout.matrices(info):
        pos = 0
        while pos < len(matrix):
            start = offset+pos
            n = min(tile, len(matrix)-pos, info.shape[-2]-start%info.shape[-2])
            base = Packed(raw[start:start+n], kind, (n,cols), width)
            weight = matrix[pos:pos+n].to(device=device, dtype=torch.float32)
            seed = codec.seed_for(f"{key}|{step}|{start}")
            data, benefits, costs = _trial(weight,base,activation,inputs,mode,seed,rate)
            # Extra graph-free steps retain the validated code indices. A fresh
            # 2% code allowance per pass could exceed the original tile budget.
            for j in range(SCALE_STEPS,scale_steps,SCALE_STEPS):
                data, delta, _ = _trial(weight,replace(base,data=data),activation,inputs,
                                         mode,seed,rate*(1.-.75*j/scale_steps),codes=False)
                benefits += delta
            for i in np.flatnonzero(benefits > 0):
                rank = float(benefits[i]), -int(start+i)
                if len(top) < limit or rank > top[0][:2]:
                    entry = (*rank, int(costs[i]), data[i].reshape(-1).copy())
                    if len(top) < limit:
                        heapq.heappush(top,entry)
                    else:
                        heapq.heapreplace(top,entry)
            pos += n
        offset += len(matrix)
    if offset != rows:
        raise ValueError("Incomplete portable projection")
    changes = {-idx:row for _,idx,_,row in top}
    changed = sum(c for _,_,c,_ in top)
    total = rows*cols//(8 if kind.name=="IQ2_S" else 4) if kind.name in _CODE_TYPES else 0
    if changed > total*CODE_LIMIT//100:
        raise ValueError("Exceeded portable matrix code budget")
    return changes or None, dict(rows=rows, accepted_rows=len(top), changed_codes=changed,
                                 code_limit_pct=CODE_LIMIT, scale_steps=scale_steps,
                                 train_loss_reduction=math.fsum(v for v,_,_,_ in top))
