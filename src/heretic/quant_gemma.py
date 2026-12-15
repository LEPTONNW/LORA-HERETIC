# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gemma 4 31B precision floors and equal-budget tied-embedding trials."""
from __future__ import annotations

import math
import os

from .quant_budget import WIDE_ORDER, _PROJECTIONS, iq2_floors

POLICY = "gemma4-31b-tied-v1"
HEAD = "model.language_model.embed_tokens.weight"
HEADS = ("Q3_K", "Q4_K")
MINIMUM = {"IQ2_XS": "IQ2_XXS", "IQ2_S": "IQ2_XS", "IQ2_S_M": "IQ2_XS",
           "IQ3_XS": "IQ2_S", "IQ3_S": "IQ3_XXS"}
# Zero-based layer indices used by the projection-specific precision floors.
CRITICAL = (1, 52, 53, 57, 58, 59)
VALUE = (1, 52, 57, 58)


def enabled(profile, target):
    from .quantization import TARGETS
    return (profile in MINIMUM and target == TARGETS[profile]
            and os.environ.get("HERETIC_GSQ_LEGACY_IQ") != "1")


def grid(profile):
    return WIDE_ORDER[WIDE_ORDER.index(MINIMUM[profile]):]


def required(profile, *, gguf=False):
    """Mandatory minima. Layer indices are zero-based. V is absent every sixth layer."""
    floors = iq2_floors(gguf=gguf, wide=True) if profile == "IQ2_S_M" else {}
    for i in range(60):
        for role, path in _PROJECTIONS.items():
            if role == "attn_v" and i % 6 == 5:
                continue
            key = (f"blk.{i}.{role}.weight" if gguf
                   else f"model.language_model.layers.{i}.{path}.weight")
            minimum = MINIMUM[profile]
            if profile == "IQ2_XS":
                if i < 4 or i >= 52:
                    minimum = "IQ2_XS"
                if role == "attn_output":
                    minimum = "IQ2_S"
                elif role == "attn_v":
                    minimum = "IQ3_S" if i in VALUE else "IQ3_XXS"
                elif role == "ffn_down":
                    minimum = "IQ3_S" if i in CRITICAL else "IQ2_XS"
            elif profile in ("IQ2_S", "IQ2_S_M"):
                if profile == "IQ2_S" and (i < 4 or i >= 52):
                    minimum = "IQ2_S"
                if role in ("attn_output", "attn_v"):
                    minimum = "IQ3_S"
                elif role == "ffn_down":
                    minimum = "IQ3_S" if i in CRITICAL else "IQ2_S"
                    if i == 59:
                        minimum = "IQ4_XS"
            else:
                higher = profile == "IQ3_S"
                if role.startswith("ffn_") or i in CRITICAL or higher:
                    minimum = "IQ3_XXS"
                if role == "attn_output":
                    minimum = "Q4_K" if higher and i in CRITICAL else "IQ3_S"
                elif role == "attn_v":
                    minimum = "IQ3_S" if higher or i in VALUE else "IQ3_XXS"
                    if higher and i in VALUE:
                        minimum = "Q4_K"
                elif role == "ffn_down":
                    if i in CRITICAL:
                        minimum = "Q4_K" if higher else "IQ4_XS"
                    elif higher:
                        minimum = "IQ3_S"
            minimum = max(minimum, floors.get(key, minimum), key=WIDE_ORDER.index)
            if minimum != MINIMUM[profile]:
                floors[key] = minimum
    return floors


def protect(profile, names, cost, heads, dynamic, limit):
    """Keep the ranked sensitivity upgrades that fit BOTH exact native byte budgets."""
    mandatory = required(profile)
    if names[-1] != HEAD or not mandatory.keys() <= set(names):
        raise ValueError("Unexpected Gemma 4 decoder")
    levels = [WIDE_ORDER.index(mandatory.get(k, MINIMUM[profile])) for k in names[:-1]]
    # An upgrade already covered by a static minimum costs no extra bytes.
    extras = [k for k, fmt in dynamic.items()
              if WIDE_ORDER.index(fmt) > WIDE_ORDER.index(mandatory.get(k, MINIMUM[profile]))]
    low = sum(int(row[j]) for row, j in zip(cost[:-1], levels, strict=True))
    unit = math.gcd(*(int(d) for d in (cost[:-1] - cost[:-1, :1]).flat))
    budgets = [divmod(limit - low - size, unit) for size in heads]
    if min(x for x, _ in budgets) < 0 or len({r for _, r in budgets}) != 1:
        raise ValueError("Incompatible tied-embedding budgets")
    mask = (1 << (max(x for x, _ in budgets) + 1)) - 1
    shifts = [tuple(int(value - row[j]) // unit for value in row[j:])
              for row, j in zip(cost[:-1], levels, strict=True)]

    def fits(count):
        chosen = set(extras[:count])
        bits = 1
        for name, j, values in zip(names[:-1], levels, shifts, strict=True):
            start = WIDE_ORDER.index(dynamic[name]) - j if name in chosen else 0
            expanded = 0
            for shift in values[start:]:
                expanded |= bits << shift
            bits = expanded & mask
        return all((bits >> goal) & 1 for goal, _ in budgets)

    count = len(extras)
    if not fits(count):
        if not fits(0):
            raise ValueError("No common exact payload for both tied embeddings")
        lo, hi = 0, count
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if fits(mid):
                lo = mid
            else:
                hi = mid
        count = lo
    return {**mandatory, **{k: dynamic[k] for k in extras[:count]}}


def validate(profile, plan, *, gguf=False, head=None, floors=None):
    key = "token_embd.weight" if gguf else HEAD
    if len(plan) != 411 or plan.get(key) not in HEADS or (head and plan[key] != head):
        raise ValueError("Unexpected tied embedding or matrix count")
    formats = grid(profile)
    mandatory = required(profile, gguf=gguf)
    if not mandatory.keys() <= plan.keys() or (floors is not None and
            (not mandatory.keys() <= floors.keys() or not floors.keys() <= plan.keys())):
        raise ValueError("Missing protected decoder projection")
    for name, fmt in plan.items():
        if name == key:
            continue
        minimum = mandatory.get(name, formats[0])
        if floors is not None:
            minimum = max(minimum, floors.get(name, minimum), key=WIDE_ORDER.index)
        if fmt not in formats or formats.index(fmt) < formats.index(minimum):
            raise ValueError(f"{profile} · {name} requires at least {minimum}, got {fmt}")


def with_groups(layout, rows, labels):
    """Recover exact group totals before scoring a raw Fast candidate."""
    if not labels:
        return layout
    result = {}
    for row in rows:
        name = row["name"]
        item = result.setdefault(labels[name], dict(bytes=0, matrices=0, elements=0))
        item["bytes"] += layout["matrix_bytes"][name]
        item["elements"] += row["n"]
        item["matrices"] += 1
    for item in result.values():
        item["bpw"] = 8 * item["bytes"] / item["elements"]
    if sum(v["bytes"] for v in result.values()) + layout["fixed_f32_bytes"] != layout["bytes"]:
        raise ValueError("Fast group budgets do not match payload")
    return dict(layout, group_budgets=result)
