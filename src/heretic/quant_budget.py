# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gemma 4 31B mixed-precision budgets and protected decoder blocks."""
from __future__ import annotations

import os
import re

IQ2_TARGET = 2.75
IQ2_M_TARGET = 2.90
OLD_IQ2_M = "IQ2_S_M"
UNIFIED = "iq2-scaled-v1"


def canonical(profile):
    return "IQ2_M" if profile == OLD_IQ2_M else profile


def unified():
    # Only resumed pre-unification searches use the original profile-specific limits.
    return os.environ.get("HERETIC_GSQ_UNIFIED", UNIFIED) == UNIFIED


def legacy_m(profile):
    return profile == "IQ2_M" and not unified()


MODELSIZE = 30697345596
MATRIXSIZE = 30696013824
# All new IQ searches share the same manual range and byte budget policy.
# Upper limits use the highest matrix format available to each allocator.
MANUAL_LIMITS = {
    "IQ2_XS": (2.4602, 8.50),
    "IQ2_S": (2.4602, 8.50),
    "IQ2_M": (2.4602, 8.50),
    "IQ3_XS": (2.4602, 8.50),
    "IQ3_S": (2.4602, 8.50),
    "Q4_K_M": (4.5959, 6.5625),
}


def parse_bpw(profile, raw):
    profile = canonical(profile)
    if profile not in MANUAL_LIMITS:
        raise ValueError(f"{profile} 형식은 수동 bpw를 지원하지 않습니다.")
    text = str(raw).strip()
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]{1,4})?", text):
        raise ValueError("bpw는 소수점 아래 네 자리까지 숫자로 입력하세요.")
    value = float(text)
    low, high = MANUAL_LIMITS[profile]
    if not (0 < value < 9 and low <= value <= high):
        raise ValueError(f"{profile} · {low:g}~{high:g} bpw 사이로 입력하세요.")
    return value


ORDER = ("IQ2_S", "IQ3_S", "Q4_0", "Q5_0", "Q8_0")
WIDE_ORDER = (
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K",
    "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K", "Q8_0",
)
WIDE_PROFILES = ("IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XS", "IQ3_S")


def wide_grid(profile, rows):
    """Keep the original candidate order for resumable pre-expansion jobs."""
    if profile not in WIDE_PROFILES or not rows or "IQ1_S" not in rows[0].get("types", {}):
        return False
    if any(not set(WIDE_ORDER).issubset(r["types"]) for r in rows):
        raise ValueError("Incomplete 11-format sensitivity table")
    return True


def check_wide_plan(plan, *, gguf=False):
    head = "token_embd.weight" if gguf else "model.language_model.embed_tokens.weight"
    if plan.get(head) != "Q8_0" or not set(plan.values()).issubset(WIDE_ORDER):
        raise ValueError("Expected the 11-format IQ grid and Q8_0 tied embedding")



_PROJECTIONS = {
    "ffn_down": "mlp.down_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
    "attn_k": "self_attn.k_proj", "attn_q": "self_attn.q_proj",
    "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
}
# Legacy IQ2_S_M checkpoints only. New jobs never reserve these 53 matrices.
_Q5 = {
    52: {"ffn_up", "attn_v"},
    53: {"ffn_down", "ffn_up", "attn_k"},
    54: {"attn_v"},
    55: {"attn_v"},
    56: {"attn_output"},
    58: {"ffn_up", "attn_v"},
    59: {"ffn_up", "attn_k"},
}


def gguf_profile(profile):
    """IQ2_M is an allocation preset. Its GGUF file type is standard IQ2_S."""
    return "IQ2_S" if canonical(profile) == "IQ2_M" else profile


def iq2_floors(*, gguf=False, wide=False):
    floors = {}
    for layer in range(52, 60):
        for key, path in _PROJECTIONS.items():
            if layer in (53, 59) and key == "attn_v":
                continue  # No separate v_proj tensor in these two blocks.
            if layer == 52 and key == "attn_output":
                continue  # The reference leaves this one at IQ2_S.
            name = (f"blk.{layer}.{key}.weight" if gguf
                    else f"model.language_model.layers.{layer}.{path}.weight")
            high = "Q8_0" if wide else "Q5_0"
            floors[name] = high if key in _Q5.get(layer, ()) else "IQ3_S"
    return floors


def check_iq2_plan(plan, *, gguf=False, wide=False):
    floors = iq2_floors(gguf=gguf, wide=wide)
    order = WIDE_ORDER if wide else ORDER
    for key, minimum in floors.items():
        if plan.get(key) not in order[order.index(minimum):]:
            raise ValueError(f"IQ2_M minimum precision mismatch: {key} requires {minimum} or higher.")
    return floors
