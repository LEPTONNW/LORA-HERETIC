# SPDX-License-Identifier: AGPL-3.0-or-later
"""RCO Gumbel draws. A draw count is distinct from a concurrent model batch."""
from __future__ import annotations

import math

import numpy as np
import torch

MIB = 1024**2
GIB = 1024*MIB
LIMITS = {"balanced": 8, "high": 16, "high_plus": 32}
VERSION = "adaptive-draws-v2"


def checkpoint_limit(state):
    """Use the original preset, before High+ is normalized to High for GSQ."""
    version = state.get("rco_sampling")
    if version is None:
        return None
    if version not in ("adaptive-draws-v1", VERSION):
        raise ValueError("Unknown RCO sampling checkpoint.")
    args = state.get("args", [])
    if len(args) < 2 or args[0] != "--quality" or args[1] not in LIMITS:
        raise ValueError("Missing RCO quality preset in checkpoint.")
    if version == "adaptive-draws-v1" and args[1] == "high_plus":
        return 16
    return LIMITS[args[1]]


def host_room(percent=90):
    import psutil
    mem = psutil.virtual_memory()
    return max(0, mem.available - mem.total*(100-percent)//100)


def device_room(device, percent=90):
    from .quant_memory import _snapshot
    budget = _snapshot(device)
    # Count live tensors, allow reuse of idle allocator blocks, leave a margin
    # for fragmentation, cuBLAS and changes in external memory use.
    return max(0, budget.allowance(percent)-torch.cuda.memory_allocated(device)-512*MIB)


def demand(limit, prev, disagreement):
    """Raise by at most 2x. As choices converge fewer draws are useful."""
    if limit not in LIMITS.values():
        raise ValueError("Invalid RCO sampling limit")
    desired = 2 + round((limit-2)*min(1., max(0., disagreement)*4))
    return max(2, min(limit, desired, 2*prev))


def disagreement(choices):
    """Mean fraction of matrices differing between two independent draws."""
    a = np.asarray(choices)
    left, right = np.triu_indices(len(a), 1)
    return float((a[left] != a[right]).mean()) if len(left) else 0.


def grouped_samples(leaf, temperature, dp, rng, draws):
    """Batched exact DP with an independent hard choice and STE per draw."""
    noise = torch.empty((draws, *leaf.shape), dtype=leaf.dtype)
    for slot in noise:
        slot.exponential_(generator=rng)
    scores = (leaf - noise.clamp_min_(1e-30).log_()) / temperature
    decisions = dp.batch(-scores.detach())
    soft = scores.softmax(-1)
    hard = torch.nn.functional.one_hot(torch.from_numpy(decisions), soft.shape[-1]).to(soft)
    return decisions, hard + (soft - soft.detach())


def proxy_count(dp, limit, previous, variability):
    """Bound the vectorized backtracking workspace independently of model memory."""
    count = demand(limit, previous, variability)
    largest = max(((solver.capacity+1)*(len(idx)+40) for idx,solver,_ in dp.parts), default=1)
    space = min(256*MIB, host_room()//4)
    return max(2, min(count, space // max(1, largest)))


def plan_step(history, limit, width):
    """Use observed throughput to protect the two-draw baseline, without a deadline."""
    if not history or width <= 1:
        return 2
    last = history[-1]
    want = demand(limit, last["draws"], last["disagreement"])
    # A warm-up step establishes a local sequential cost. The second tries
    # two lanes. Only spend measured savings, never assume perfect scaling.
    observed = [r for r in history if r["parallel"] > 1 and not r["retry"]]
    if not observed:
        return 2
    baseline = history[0]["draw_seconds"]
    recent = observed[-3:]
    per_draw = sum(r["draw_seconds"] for r in recent)/sum(r["draws"] for r in recent)
    affordable = int(.95*baseline/max(1.e-6,per_draw))
    return max(2,min(want, affordable))


def capacity(ram, vram, activation, layer, *, limit=16):
    """Admit optional work only. One ordinary draw always remains possible."""
    # RAM holds one layer-input history per live draw. The biggest projection
    # also needs CPU FP32 decode space plus BF16 and two 32 MiB pinned slabs.
    host = 768*MIB + 64*MIB
    # Two layers (base and alternative) can coexist. Lerp gradients and
    # attention scratch are private to each concurrent draw.
    fixed = 4*layer + 512*MIB
    per_lane = 3*layer + 1536*MIB
    lanes = min(limit, (ram-host)//max(1,activation), (vram-fixed)//max(1,per_lane))
    return max(1, lanes), lanes >= 1
