# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gemma 4 31B precision floors and equal-budget tied-embedding trials."""
from __future__ import annotations

import math
import os

from .quant_budget import WIDE_ORDER, _PROJECTIONS, iq2_floors, unified, IQ2_TARGET
from .quant_policy import adaptive, aligned

POLICY = "gemma4-31b-tied-v1"
HEAD = "model.language_model.embed_tokens.weight"
HEADS = ("Q3_K", "Q4_K")
MINIMUM = {"IQ2_XS": "IQ2_XXS", "IQ2_S": "IQ2_XS", "IQ2_M": "IQ2_XS",
           "IQ3_XS": "IQ2_S", "IQ3_S": "IQ3_XXS"}
# Zero-based layer indices used by the projection-specific precision floors.
CRITICAL = (1, 52, 53, 57, 58, 59)
VALUE = (1, 52, 57, 58)
LATE_QK = {"IQ2_XS": "IQ2_S", "IQ2_S": "IQ2_S", "IQ2_M": "IQ2_S",
           "IQ3_XS": "IQ3_XXS", "IQ3_S": "IQ3_S"}


# Stored bytes per 256 elements in WIDE_ORDER. IQ1 remains an opt-in
# wide proposal for the least sensitive early Gate/Up matrices only.
_BLOCK_BYTES = dict(zip(WIDE_ORDER, (50, 56, 66, 74, 82, 84, 98, 110, 136, 144, 272), strict=True))


def target_bpw(profile):
    from .quantization import TARGETS
    requested, _, value = os.environ.get("HERETIC_GSQ_DEPTH_PAIR", "").partition(":")
    return float(value) if requested == profile and value else TARGETS[profile]


def scaled(fmt, profile):
    """Round down the IQ2_S floor to a legal GGML block within this budget."""
    if not unified() or fmt in WIDE_ORDER[:2]:
        return fmt
    limit = _BLOCK_BYTES[fmt] * target_bpw(profile) / IQ2_TARGET
    return next((k for k in reversed(WIDE_ORDER[2:]) if _BLOCK_BYTES[k] <= limit), "IQ2_XXS")


def minimum(profile):
    return scaled(MINIMUM["IQ2_S"], profile) if unified() else MINIMUM[profile]


def policy():
    if unified() and adaptive():
        return "gemma4-31b-iq2-scaled-v1"
    if adaptive():
        return "gemma4-31b-tied-v3"
    return "gemma4-31b-tied-v2" if aligned() else POLICY


def fast_plans(plan, winning_head):
    """Compare equal budgets first. Isolate importance weighting on the better head."""
    heads = (plan, plan["alternative"])
    for layout in heads:
        yield "fast_" + layout["embedding_type"].lower(), layout
    if adaptive():
        head = winning_head()
        layout = next(item for item in heads if item["embedding_type"] == head)
        yield "fast_" + head.lower() + "_plain", dict(layout, embedding_imatrix=False)


class InfeasiblePair(ValueError):
    """A manual budget cannot accommodate both shared embedding formats."""


def enabled(profile, target):
    from .quantization import TARGETS
    paired = os.environ.get("HERETIC_GSQ_DEPTH_PAIR") == f"{profile}:{target:.4f}"
    return (profile in MINIMUM and (target == TARGETS[profile] or paired)
            and os.environ.get("HERETIC_GSQ_LEGACY_IQ") != "1")


def grid(profile):
    return WIDE_ORDER[WIDE_ORDER.index(minimum(profile)):]


def required(profile, *, gguf=False):
    """Mandatory minima. Layer indices are zero-based. V is absent every sixth layer."""
    requested = profile
    if unified():
        profile = "IQ2_S"
    floors = iq2_floors(gguf=gguf, wide=True) if profile == "IQ2_M" else {}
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
            elif profile in ("IQ2_S", "IQ2_M"):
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
            if i >= 50 and role in ("attn_q", "attn_k") and aligned():
                minimum = max(minimum, LATE_QK[profile], key=WIDE_ORDER.index)
            minimum = max(minimum, floors.get(key, minimum), key=WIDE_ORDER.index)
            if minimum != MINIMUM[profile]:
                floors[key] = scaled(minimum, requested)
    return floors


def rebalance(profile, rows, cost, original, edited):
    """Trade optional Down floors for attention and MLP precision in sensitive layers.

    Start from the old feasible set. Retain ARA and O/V upgrades and all static
    minima. The exact two-head feasibility check runs again after ranking.
    """
    mandatory = required(profile)
    levels = {name: WIDE_ORDER.index(fmt) for name, fmt in mandatory.items()}
    base = WIDE_ORDER.index(minimum(profile))
    keep, down, focus = {}, [], []
    for i, row in enumerate(rows[:-1]):
        name, layer = row["name"], row["layer"]
        low = levels.get(name, base)
        old = original.get(name, minimum(profile))
        if (name in edited or name.endswith((".o_proj.weight", ".v_proj.weight"))
                or (name.endswith(".down_proj.weight") and (layer == 0 or layer >= 50))):
            keep[name] = old
            continue
        def benefit(fmt, start=low):
            index = WIDE_ORDER.index(fmt)
            a, b = (row["types"][kind] for kind in (WIDE_ORDER[start], fmt))
            gain = .65*(a["validation"]-b["validation"]) + .35*(a["nmse"]-b["nmse"])
            return gain * row["influence"] * row["n"]**.7 / int(cost[i, index]-cost[i, start])

        if name.endswith(".down_proj.weight") and WIDE_ORDER.index(old) > low:
            down.append((benefit(old, WIDE_ORDER.index(old)-1), name, old, low))
        elif layer in CRITICAL and name.endswith((".q_proj.weight", ".k_proj.weight",
                                                ".gate_proj.weight", ".up_proj.weight")):
            qk = name.endswith((".q_proj.weight", ".k_proj.weight"))
            hotspot = qk and layer in (52, 57)
            if unified():
                options = tuple(dict.fromkeys(scaled(k, profile) for k in ("IQ3_XXS", "IQ3_S")))
            else:
                options = ("IQ3_XXS", "IQ3_S") if profile.startswith("IQ2") else ("IQ3_S", "Q4_K")
            start = row["types"][WIDE_ORDER[low]]
            for fmt in (options[-1:] if hotspot else options):
                estimate = row["types"][fmt]
                if (WIDE_ORDER.index(fmt) > low and estimate["validation"] < start["validation"]
                        and estimate["nmse"] < start["nmse"]):
                    focus.append((0 if hotspot else 1, -benefit(fmt), name, fmt))
    # Retain the strongest non-ARA Down protections. Allow a one-level
    # reduction on up to ten others. DP may buy their original level back.
    down.sort(reverse=True)
    flexible = min(10, len(down))
    split = len(down) - flexible
    for _, name, old, _ in down[:split]:
        keep[name] = old
    for _, name, old, low in down[split:]:
        keep[name] = WIDE_ORDER[max(low, WIDE_ORDER.index(old)-1)]
    # Avoid pinning all 24 critical tensors. Protect the Q/K hotspots first,
    # then buy one efficient upgrade per remaining projection family.
    bought = set()
    for priority, _, name, fmt in sorted(focus):
        family = name.split(".")[-2]
        if priority and family in bought:
            continue
        keep[name] = fmt
        bought.add(family)
    return keep


def protect(profile, names, cost, heads, dynamic, limit):
    """Keep the ranked sensitivity upgrades that fit BOTH exact native byte budgets."""
    mandatory = required(profile)
    if names[-1] != HEAD or not mandatory.keys() <= set(names):
        raise ValueError("Unexpected Gemma 4 decoder")
    levels = [WIDE_ORDER.index(mandatory.get(k, minimum(profile))) for k in names[:-1]]
    # An upgrade already covered by a static minimum costs no extra bytes.
    extras = [k for k, fmt in dynamic.items()
              if WIDE_ORDER.index(fmt) > WIDE_ORDER.index(mandatory.get(k, minimum(profile)))]
    low = sum(int(row[j]) for row, j in zip(cost[:-1], levels, strict=True))
    unit = math.gcd(*(int(d) for d in (cost[:-1] - cost[:-1, :1]).flat))
    budgets = [divmod(limit - low - size, unit) for size in heads]
    if min(x for x, _ in budgets) < 0 or len({r for _, r in budgets}) != 1:
        raise InfeasiblePair("Incompatible tied-embedding budgets")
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
            raise InfeasiblePair("No common exact payload for both tied embeddings")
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
    from . import quant_depth
    key = "token_embd.weight" if gguf else HEAD
    if len(plan) != 411 or plan.get(key) not in HEADS or (head and plan[key] != head):
        raise ValueError("Unexpected tied embedding or matrix count")
    if quant_depth.depth_grid(profile, floors):
        return quant_depth.validate(plan, floors, gguf=gguf, profile=profile)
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
