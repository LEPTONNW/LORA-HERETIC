# SPDX-License-Identifier: AGPL-3.0-or-later
"""Legal GGML code neighborhoods. Only the index fields of a block can change."""
from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch

# (candidate count INCLUDING the incumbent, scalar weights per code)
SPECS = {"IQ1_S": (4,8), "IQ1_M": (4,8), "IQ2_XXS": (4,8), "Q2_K": (4,1), "IQ4_XS": (5,1),
         "IQ2_XS": (4, 8), "IQ2_S": (4, 8), "IQ3_XXS": (5, 4), "IQ3_S": (5, 4),
         "Q4_0": (5, 1), "Q4_K": (5, 1), "Q5_0": (6, 1), "Q6_K": (6, 1), "Q8_0": (6, 1)}
_LEVELS = {"Q2_K": 4, "IQ4_XS": 16, "Q4_0": 16, "Q4_K": 16, "Q5_0": 32, "Q6_K": 64, "Q8_0": 256}


def _unbits(data, bits, stride):
    # GGML interleaves lanes within each run (e.g. 16 low then 16 high nibbles).
    shifts = np.arange(0, 8, bits, dtype=np.uint8)[None, :, None]
    lanes = data.reshape(-1, 1, stride) >> shifts
    return (lanes & ((1 << bits) - 1)).reshape(len(data), -1)


def _bits(values, bits, stride):
    lanes = values.astype(np.uint8, copy=False).reshape(-1, 8 // bits, stride)
    shifts = np.arange(0, 8, bits, dtype=np.uint8)[None, :, None]
    return np.bitwise_or.reduce((lanes & ((1 << bits) - 1)) << shifts, axis=1).reshape(len(values), -1)


def read_ids(data, kind):
    """Indices in forward weight order, one row per GGML block."""
    if kind == "IQ1_S":
        flags = data[:,34:50].view("<u2")
        high = (flags[:,:,None] >> np.array([0,3,6,9],dtype=np.uint16)) & 7
        return data[:,2:34].astype(np.uint16) | (high.reshape(len(data),32) << 8)
    if kind == "IQ1_M":
        high = _unbits(data[:,32:48],4,1).astype(np.uint16) & 7
        return data[:,:32].astype(np.uint16) | (high << 8)
    if kind == "IQ2_XXS":
        return data[:,2:].reshape(-1,8,8)[:,:,:4].reshape(len(data),32)
    if kind == "Q2_K":
        return _unbits(data[:,16:80],2,32)
    if kind == "IQ4_XS":
        return _unbits(data[:,8:],4,16)
    if kind == "IQ2_XS":
        return data[:, 2:66].view("<u2") & 511
    if kind == "IQ2_S":
        return data[:, 2:34].astype(np.uint16) + 256 * _unbits(data[:, 66:74], 2, 1).astype(np.uint16)
    if kind == "IQ3_XXS":
        return data[:, 2:66]
    if kind == "IQ3_S":
        return data[:, 2:66].astype(np.uint16) + 256 * _unbits(data[:, 66:74], 1, 1).astype(np.uint16)
    if kind == "Q4_0":
        return _unbits(data[:, 2:], 4, 16)
    if kind == "Q5_0":
        return _unbits(data[:, 6:], 4, 16) + (_unbits(data[:, 2:6], 1, 1) << 4)
    if kind == "Q8_0":
        return data[:, 2:] ^ 128
    if kind == "Q4_K":
        return _unbits(data[:, 16:], 4, 32)
    if kind == "Q6_K":
        return _unbits(data[:, :128], 4, 64) + (_unbits(data[:, 128:192], 2, 32) << 4)
    raise ValueError(f"Unknown block format {kind}")


def write_ids(data, kind, ids):
    """Keep IQ signs, subscales, K minima and all other non-index fields intact."""
    if kind == "IQ1_S":
        data[:,2:34] = ids & 255
        flags = data[:,34:50].view("<u2")
        high = (ids >> 8).reshape(-1,8,4) << np.array([0,3,6,9],dtype=np.uint16)
        flags[:] = (flags & 0xf000) | np.bitwise_or.reduce(high,axis=2)
    elif kind == "IQ1_M":
        data[:,:32] = ids & 255
        data[:,32:48] = (data[:,32:48] & 0x88) | _bits(ids >> 8,4,1)
    elif kind == "IQ2_XXS":
        data[:,2:].reshape(-1,8,8)[:,:,:4] = ids.reshape(-1,8,4)
    elif kind == "Q2_K":
        data[:,16:80] = _bits(ids,2,32)
    elif kind == "IQ4_XS":
        data[:,8:] = _bits(ids,4,16)
    elif kind == "IQ2_XS":
        fields = data[:, 2:66].view("<u2")
        fields[:] = (fields & 0xfe00) | ids
    elif kind == "IQ2_S":
        data[:, 2:34] = ids & 255
        data[:, 66:74] = _bits(ids >> 8, 2, 1)
    elif kind == "IQ3_XXS":
        data[:, 2:66] = ids
    elif kind == "IQ3_S":
        data[:, 2:66] = ids & 255
        data[:, 66:74] = _bits(ids >> 8, 1, 1)
    elif kind == "Q4_0":
        data[:, 2:] = _bits(ids, 4, 16)
    elif kind == "Q5_0":
        data[:, 2:6] = _bits(ids >> 4, 1, 1)
        data[:, 6:] = _bits(ids, 4, 16)
    elif kind == "Q8_0":
        data[:, 2:] = ids ^ 128
    elif kind == "Q4_K":
        data[:, 16:] = _bits(ids, 4, 32)
    elif kind == "Q6_K":
        data[:, :128] = _bits(ids, 4, 64)
        data[:, 128:192] = _bits(ids >> 4, 2, 32)
    else:
        raise ValueError(f"Unknown block format {kind}")


@lru_cache(maxsize=len(SPECS))
def neighbors(kind):
    """Index zero is always the existing code. Resolve ties by GGML index."""
    count, width = SPECS[kind]
    if width == 1:
        n = _LEVELS[kind]
        ids = np.arange(n, dtype=np.int32)
        # Nearest distinct legal values, even at an end of the grid.
        if kind == "IQ4_XS":
            import gguf
            ids = np.asarray(gguf.quants.IQ4_NL.kvalues,dtype=np.int32)
        order = np.abs(ids[:, None] - ids).argsort(axis=1, kind="stable")[:, :count]
        return order.astype(np.uint8)
    import gguf
    cls = getattr(gguf.quants, kind)
    cls.init_grid()
    grid = cls.grid.reshape(cls.grid_shape).astype(np.int32)
    sq = (grid * grid).sum(1)
    distance = sq[:, None] + sq - 2 * (grid @ grid.T)
    order = distance.argsort(axis=1, kind="stable")[:, :count]
    if not np.array_equal(order[:, 0], np.arange(len(grid))):
        raise ValueError(f"Duplicate grid entries in {kind}")
    return order.astype(np.uint16)


def _chunks(packed):
    blocks = packed.data.reshape(-1, packed.data.shape[-1])
    if not np.shares_memory(blocks, packed.data):
        raise ValueError("Expected contiguous GGML rows")
    step = 2**21 // packed.width
    for offset in range(0, len(blocks), step):
        yield offset * packed.width, blocks[offset:offset+step]


def expand(packed, device):
    """Decode candidates once per layer with the same decoder used by final validation."""
    kind = packed.kind.name
    count, width = SPECS[kind]
    lookup = neighbors(kind)
    table = torch.empty((math.prod(packed.shape)//width, count, width),
                        device=device, dtype=torch.bfloat16)
    for start, src in _chunks(packed):
        ids = read_ids(src, kind)
        buf = src.copy()
        part = replace(packed, data=buf[:, None, :], shape=(len(buf), packed.width))
        values = table[start//width:start//width+ids.size]
        for slot in range(count):
            if slot:
                write_ids(buf, kind, lookup[ids, slot])
            # Decode packed alternatives at the table's destination. CPU
            # streaming keeps the host table, without a second staging table.
            values[:, slot].copy_(part.materialize(table.device).view(-1, width))
    return table


def repack(packed, selected, gain):
    """Apply winners to a private, scale-rounded copy. Never change byte counts."""
    kind = packed.kind.name
    count, width = SPECS[kind]
    sel = selected.detach().cpu().numpy().reshape(-1)
    if sel.dtype != np.uint8 or len(sel)*width != math.prod(packed.shape) or sel.max() >= count:
        raise ValueError(f"Invalid choices for {kind}")
    lookup = neighbors(kind)
    result = packed.scaled(gain)
    for start, dst in _chunks(result):
        ids = read_ids(dst, kind)
        choices = sel[start//width:start//width+ids.size].reshape(ids.shape)
        if choices.any():
            write_ids(dst, kind, lookup[ids, choices])
    return result
