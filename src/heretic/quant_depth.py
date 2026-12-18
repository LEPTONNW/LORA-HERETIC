# SPDX-License-Identifier: AGPL-3.0-or-later
"""IQ depth proposals using the measured 2.75 bpw distribution and local errors."""
from __future__ import annotations

import math
from collections import defaultdict
from statistics import median

from .quant_budget import IQ2_TARGET, WIDE_PROFILES, _PROJECTIONS, WIDE_ORDER

RECIPE = "depth-iq2-v1"
SCALED = "depth-iq-scaled-v1"


def recipe(profile, target):
    if profile not in WIDE_PROFILES:
        return None
    if profile == "IQ2_S" and target == IQ2_TARGET:
        return RECIPE
    return SCALED


def manual_pair(profile, target, entries, gguf):
    """Check both shared embedding budgets from tensor shapes before calibration."""
    import numpy as np
    from . import quant_gemma as gemma
    from .quant_budget import MODELSIZE, MATRIXSIZE

    names = [f"model.language_model.layers.{i}.{suffix}.weight"
             for i in range(60) for proj, suffix in _PROJECTIONS.items()
             if proj != "attn_v" or i % 6 != 5] + [gemma.HEAD]
    counts = [math.prod(entries[k].shape) for k in names]
    if sum(counts) != MATRIXSIZE:
        raise ValueError("Unexpected decoder matrix sizes")

    def size(n, fmt):
        block, width = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[fmt]]
        return n // block * width

    cost = np.array([[size(n, fmt) for fmt in WIDE_ORDER] for n in counts], dtype=np.int64)
    heads = [size(counts[-1], fmt) for fmt in gemma.HEADS]
    limit = int(target * MODELSIZE / 8) - 4 * (MODELSIZE - MATRIXSIZE)
    if limit > int(cost[:-1, -1].sum()) + min(heads):
        return False
    try:
        gemma.protect(profile, names, cost, heads, {}, limit)
    except gemma.InfeasiblePair:
        return False
    return True

TAGS = ("fast_depth", "fast_depth_wide")
# Quantiles in bytes per 256 weights, sorted separately within each role and
# depth quartile. Derived from the non-MTP Qwen3.8-27B IQ2_S GGUF header at
# https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/tree/d562806
# Only full attention is comparable. Never transfer layer indices or weights.
PRIOR = {
    "ffn_gate": (
        (50, 50, 56, 56, 66, 66, 66, 66, 66, 66, 74, 74, 74, 74, 82, 82),
        (50, 56, 56, 66, 66, 66, 66, 66, 66, 74, 74, 74, 82, 82, 84, 98),
        (56, 66, 66, 66, 74, 82, 82, 82, 82, 82, 82, 84, 84, 84, 84, 98),
        (66, 74, 84, 84, 98, 98, 98, 98, 98, 98, 98, 98, 98, 110, 110, 144),
    ),
    "ffn_up": (
        (56, 56, 56, 56, 66, 66, 66, 66, 66, 66, 74, 74, 74, 82, 82, 84),
        (50, 66, 66, 74, 74, 74, 74, 82, 82, 82, 82, 84, 84, 98, 98, 98),
        (66, 74, 82, 82, 82, 82, 82, 82, 82, 82, 84, 84, 98, 98, 98, 98),
        (74, 74, 82, 82, 82, 98, 98, 110, 110, 110, 110, 110, 110, 110, 136, 144),
    ),
    "ffn_down": (
        (66, 66, 66, 66, 66, 66, 66, 82, 82, 82, 82, 84, 84, 98, 110, 144),
        (66, 66, 66, 66, 66, 74, 74, 82, 82, 82, 84, 84, 98, 98, 98, 98),
        (66, 74, 82, 82, 82, 82, 84, 84, 84, 98, 98, 98, 110, 110, 110, 110),
        (82, 98, 98, 98, 98, 98, 98, 110, 110, 110, 110, 110, 110, 110, 136, 144),
    ),
    "attn_k": (
        (56, 82, 82, 144),
        (66, 84, 110, 136),
        (98, 98, 98, 136),
        (98, 98, 136, 144),
    ),
    "attn_q": (
        (66, 84, 84, 84),
        (66, 84, 84, 84),
        (66, 66, 84, 98),
        (74, 82, 84, 136),
    ),
    "attn_output": (
        (56, 74, 82, 98),
        (82, 98, 110, 110),
        (98, 110, 110, 110),
        (110, 110, 110, 110),
    ),
    "attn_v": (
        (50, 66, 110, 110),
        (74, 98, 110, 136),
        (110, 136, 136, 144),
        (110, 110, 136, 144),
    ),
}
ROLES = {v: k for k, v in _PROJECTIONS.items()}


def role(key):
    return ROLES[".".join(key.split(".")[-3:-1])]


def _loss(row, fmt):
    item = row["types"][fmt]
    bins = sorted(row["train_batches"][list(row["types"]).index(fmt)])
    value = (.60*item["validation"] + .25*item["nmse"] +
             .15*bins[math.ceil(.95*len(bins))-1]) * row["influence"]
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid depth sensitivity")
    return value


def _minimum(proj, layer):
    if proj in ("ffn_up", "ffn_gate"):
        if 4 <= layer < 30:
            return "IQ1_S"
        return "IQ2_XXS" if layer < 45 else "IQ2_S"
    if proj == "ffn_down":
        return "IQ4_XS" if layer == 59 else "IQ2_XXS" if 4 <= layer < 30 else "IQ2_S"
    if proj == "attn_output":
        return "IQ2_S" if 4 <= layer < 45 else "IQ3_S"
    if proj == "attn_v":
        return "IQ3_S"
    if proj == "attn_k":
        return "IQ3_XXS" if layer >= 30 else "IQ2_S"
    return "IQ2_S" if layer >= 45 or layer < 4 else "IQ2_XS"


def depth_grid(profile, floors):
    # Unlike the sparse base floors, this is a complete decoder-only mask.
    return profile in WIDE_PROFILES and floors is not None and len(floors) == 410


def validate(assignment, floors, *, gguf=False, profile="IQ2_S"):
    from .quant_gemma import CRITICAL, scaled
    names = set()
    low = very_low = 0
    for layer in range(60):
        for proj, suffix in _PROJECTIONS.items():
            if proj == "attn_v" and layer % 6 == 5:
                continue
            key = f"model.language_model.layers.{layer}.{suffix}.weight"
            names.add(key)
            name = f"blk.{layer}.{proj}.weight" if gguf else key
            minimum = _minimum(proj, layer)
            if proj == "ffn_down" and layer in CRITICAL and layer != 59:
                minimum = "IQ3_S"
            minimum = scaled(minimum, profile)
            floor = floors.get(key)
            fmt = assignment.get(name)
            if not (fmt in WIDE_ORDER and floor in WIDE_ORDER and
                    WIDE_ORDER.index(fmt) >= WIDE_ORDER.index(floor) >= WIDE_ORDER.index(minimum)):
                raise ValueError(f"Invalid depth allocation at {name}")
            low += floor in ("IQ1_S", "IQ1_M")
            very_low += floor == "IQ1_S"
    if names != floors.keys() or low > 14 or very_low > 4:
        raise ValueError("Invalid depth protection mask")


def proposal(rows, original, drift, edited, *, wide, profile="IQ2_S", target=IQ2_TARGET):
    """Match local sensitivity ranks to the reference distribution, then run exact DP."""
    from .quant_gemma import CRITICAL, HEAD, minimum, scaled
    ratio = target / IQ2_TARGET
    if len(rows) != 411 or len(drift) != 60 or rows[-1]["name"] != HEAD:
        raise ValueError("Depth proposals require the 60-layer Gemma decoder")
    pools = defaultdict(list)
    losses, ranks = {}, {}
    peak = max(drift) or 1.
    for row in rows[:-1]:
        name, i = row["name"], row["layer"]
        losses[name] = {fmt:_loss(row,fmt) for fmt in WIDE_ORDER}
        err = losses[name]
        jump = max(0., drift[i] - (drift[i-1] if i else 0.))
        ranks[name] = max(0., err["IQ2_XS"]-err["IQ3_S"])*(1.+jump/peak)
        pools[role(name), i//15].append(name)
    targets = {}
    for (proj, quarter), names in pools.items():
        ref = PRIOR[proj][quarter]
        for j, name in enumerate(sorted(names, key=lambda k: (ranks[k], k))):
            targets[name] = ref[(2*j+1)*len(ref)//(2*len(names))]/32

    def penalty(k, a, b):
        return max(0., losses[k][a] - losses[k][b])

    # Only the least sensitive early Gate/Up matrices may drop below 2 bits.
    # Screen the actual sub-2-bit loss too, not just their IQ2_XS rank.
    eligible = [r["name"] for r in rows[:-1] if 4 <= r["layer"] < 30
                and role(r["name"]) in ("ffn_up", "ffn_gate") and r["name"] not in edited]
    low = {}
    if wide and eligible:
        typical_rank = median(ranks[k] for k in eligible)
        for fmt, count in (("IQ1_M",14), ("IQ1_S",4)):
            pool = eligible if fmt == "IQ1_M" else list(low)
            ordered = sorted(pool, key=lambda k:(penalty(k,fmt,"IQ2_XXS"), ranks[k], k))
            middle = median(penalty(k,fmt,"IQ2_XXS") for k in eligible)
            for key in ordered[:count]:
                if penalty(key,fmt,"IQ2_XXS") <= middle and ranks[key] <= typical_rank:
                    low[key] = fmt
                    targets[key] = min(targets[key], 1.5625 if fmt == "IQ1_S" else 1.75)
    keys = sorted((k for k in ranks if role(k) == "attn_k"),
                  key=lambda k:(-penalty(k,"IQ2_S","IQ3_S"), k))
    outputs = sorted((r["name"] for r in rows[:-1] if role(r["name"]) == "attn_output"
                      and 4 <= r["layer"] < 45 and r["name"] not in edited),
                     key=lambda k:(penalty(k,"IQ2_S","IQ3_S"), ranks[k], k))
    floors = {}
    for row in rows[:-1]:
        key, layer = row["name"], row["layer"]
        proj = role(key)
        floor = _minimum(proj, layer)
        old = original.get(key, minimum(profile))
        if proj in ("ffn_gate", "ffn_up") and layer < 30:
            floor = low.get(key, "IQ2_XXS")
        if proj == "attn_k" and key in keys[:15]:
            floor = "IQ3_S"
        if proj == "attn_output":
            if not wide or key not in outputs[:20]:
                floor = "IQ3_S"
            elif key not in outputs[:8]:
                floor = "IQ3_XXS"
        floor = scaled(floor, profile)
        if (key in edited or proj in ("attn_v", "attn_k") or
                (proj == "ffn_down" and (layer in CRITICAL or layer >= 45 or
                                        WIDE_ORDER.index(old) > WIDE_ORDER.index(scaled("IQ2_S", profile))))):
            floor = max(floor, old, key=WIDE_ORDER.index)
        targets[key] = min(8.5, max(1.5625, targets[key] * ratio))
        floors[key] = floor
    return floors, targets


def costs(rows, targets, cost, empirical):
    """Soft proximity cost per weight. Keep empirical risk in the exact byte DP."""
    import torch
    n = torch.tensor([r["n"] for r in rows], dtype=torch.float64)[:, None]
    wanted = torch.tensor([targets.get(r["name"], 0.) for r in rows], dtype=torch.float64)[:, None]
    bit = torch.as_tensor(cost, dtype=torch.float64)*8/n
    err = empirical.mean(2)
    spread = (err[:, WIDE_ORDER.index("IQ2_XS")] - err[:, WIDE_ORDER.index("IQ3_S")]).abs()
    scale = max(1e-12, float(spread.median()))
    penalty = .22 * (err - err.amin(1, keepdim=True)) / scale
    distance = (bit-wanted).square() * (n / 115605504)
    result = penalty + distance
    result[-1] = 0.
    return result


def summary(matrix_bytes, rows):
    parts = defaultdict(lambda:[0,0])
    for row in rows[:-1]:
        key, i = row["name"], row["layer"]
        proj = role(key)
        for label in (proj, ("mlp" if proj.startswith("ffn_") else "attention")+f"_q{i//15+1}"):
            parts[label][0] += 8*matrix_bytes[key]
            parts[label][1] += row["n"]
    return {k: round(a/b, 6) for k,(a,b) in parts.items()}
