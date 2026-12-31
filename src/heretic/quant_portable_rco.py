# SPDX-License-Identifier: AGPL-3.0-or-later
"""Mixed GGML assignment on measured tensors, with no fixed architecture dimensions."""
from __future__ import annotations

from collections import defaultdict
import math
import operator
import re

import numpy as np
import torch

from . import quant_rco
from .quant_budget import WIDE_ORDER, WIDE_PROFILES, canonical
from .quant_groups import GroupDP


# Discrete optimization uses integer byte deltas. A single tiny projection can
# otherwise shrink the common divisor enough to require terabytes of DP state.
_INITIAL_CELLS = 8_000_000
_SAMPLE_CELLS = 1_000_000
_STEPS = {"fast": 120, "balanced": 96, "high": 120, "high_plus": 120}
_LAYER = re.compile(r"(?:^|\.)(?:blk|layers|blocks|h)\.(\d+)\.")


def _table(rows, keys, profile):
    kinds = (*WIDE_ORDER, "Q3_K") if profile in WIDE_PROFILES else ("Q3_K", "Q4_K", "Q5_K", "Q6_K")
    sizes = np.zeros((len(keys), len(kinds)), dtype=np.int64)
    risk = np.zeros_like(sizes, dtype=np.float64)
    blocks, groups, weights = [], [], []
    for i, key in enumerate(keys):
        row = rows[key]
        dims = tuple(map(operator.index, row["shape"]))
        if not dims or min(dims) <= 0:
            raise ValueError(f"Invalid dimensions for {key}")
        tag = row["group"]
        groups.append(tag)
        layer = _LAYER.search(key)
        blocks.append((tag, layer.group(1) if layer else key))
        weights.append(math.prod(dims)**.70 * (2 if tag == "embedding" else 1))
        for j, kind in enumerate(kinds):
            if kind not in row["types"]:
                continue
            if profile in WIDE_PROFILES and kind == "Q3_K" and tag != "embedding":
                continue
            item = row["types"][kind]
            size = operator.index(item["bytes"])
            loss, val, nmse = (float(item[k]) for k in ("loss", "validation", "nmse"))
            if size <= 0 or not all(math.isfinite(x) and x >= 0 for x in (loss, val, nmse)):
                raise ValueError(f"Invalid sensitivity for {key} at {kind}")
            sizes[i, j] = size
            # Match the Fast proxy including its train/validation drift term.
            risk[i, j] = (.55*(.70*loss + .30*min(.5, nmse))
                          + .45*(val + .30*max(0., val-loss)))
        if not sizes[i].any():
            raise ValueError(f"No measured {profile} format for {key}")
    mask = sizes > 0
    keep = mask.any(0)
    sizes, mask, risk = sizes[:, keep], mask[:, keep], risk[:, keep]
    kinds = [k for k, use in zip(kinds, keep) if use]
    # Pad unavailable options with a real positive cost; masking prevents their
    # selection by either the continuous or the integer projection.
    lows = np.where(mask, sizes, np.iinfo(np.int64).max).min(1)
    sizes = np.where(mask, sizes, lows[:, None])
    risk *= (np.asarray(weights)/np.median(weights))[:, None]
    risk /= max(float(risk[mask].mean()), 1.e-12)
    return kinds, sizes, mask, risk, blocks, groups


def _dual_seed(delta, scores, limit):
    """Integer Lagrangian seed for irregular, large grids. Never round byte costs."""
    idx = np.arange(len(delta))
    hi = max(1., float(scores[np.isfinite(scores)].max()) + 1.)
    lo = -hi
    best = np.where(delta == 0, scores, np.inf).argmin(1)
    for _ in range(64):
        mid = (hi+lo)/2
        candidate = (scores + delta*mid).argmin(1)
        if int(delta[idx, candidate].sum()) <= limit:
            hi, best = mid, candidate
        else:
            lo = mid
    left = limit - int(delta[idx, best].sum())
    # Resolve ties at the multiplier, including large equal-size MoE stacks.
    extra = delta - delta[idx, best, None]
    gain = scores[idx, best, None] - scores
    i, j = np.nonzero((extra > 0) & (extra <= left) & np.isfinite(gain))
    for k in np.argsort(-gain[i,j]/extra[i,j], kind="stable"):
        a, b = i[k], j[k]
        diff = int(delta[a,b] - delta[a,best[a]])
        if 0 < diff <= left:
            best[a] = b
            left -= diff
    return best


def _seed(sizes, allowed, risk, budget):
    """Largest reachable native byte count, then minimum additive sensitivity."""
    low = sizes.min(1)
    delta = sizes - low[:, None]
    unit = int(np.gcd.reduce(delta.ravel())) or 1
    spare = max(0, budget-int(low.sum()))
    scores = np.where(allowed, risk, np.inf)
    if not spare or not delta.any():
        return np.where(delta == 0, scores, np.inf).argmin(1), "minimum"
    if spare >= int(delta.max(1).sum()):
        return np.where(delta == delta.max(1, keepdims=True), scores, np.inf).argmin(1), "maximum"
    cap = spare//unit
    if len(low)*(cap+1) > _INITIAL_CELLS:
        return _dual_seed(delta, scores, spare), "integer_dual"
    prev = np.full(cap+1, np.inf)
    prev[0] = 0.
    back = np.empty((len(low), cap+1), np.uint8)
    for i, shifts in enumerate(delta//unit):
        cur = np.full_like(prev, np.inf)
        for j in np.flatnonzero(allowed[i] & (shifts <= cap)):
            d = shifts[j]
            value = prev[:cap+1-d] + scores[i,j]
            np.copyto(back[i,d:], int(j), where=value < cur[d:])
            np.minimum(cur[d:], value, out=cur[d:])
        prev = cur
    p = np.flatnonzero(np.isfinite(prev))[-1]
    seed = np.empty(len(low), np.int64)
    for i in reversed(range(len(low))):
        seed[i] = back[i,p]
        p -= delta[i, seed[i]]//unit
    return seed, "exact_dp"


def _partitions(sizes, seed, groups):
    """Bound the exact DP of each projected draw while preserving all group sums."""
    by_group = defaultdict(list)
    for i, tag in enumerate(groups):
        by_group[tag].append(i)
    assigned = np.empty(len(groups), dtype=np.int64)
    count = 0

    def split(idx):
        nonlocal count
        cost = sizes[idx]
        low, high = cost.min(1), cost.max(1)
        total = int(sizes[idx, seed[idx]].sum())
        span = min(total-int(low.sum()), int(high.sum())-total)
        unit = int(np.gcd.reduce((cost-low[:, None]).ravel())) or 1
        if len(idx) > 1 and len(idx)*(span//unit+1) > _SAMPLE_CELLS:
            # Isolate outlier row widths before per-step backtracking.
            idx = idx[np.argsort(high, kind="stable")]
            mid = len(idx)//2
            split(idx[:mid])
            split(idx[mid:])
        else:
            assigned[idx] = count
            count += 1

    for indexes in by_group.values():
        split(np.asarray(indexes))
    return assigned.tolist()


@torch.enable_grad()
def _optimize(sizes, mask, risk, blocks, groups, seed, steps):
    labels = _partitions(sizes, seed, groups)
    dp = GroupDP(labels, sizes, seed=seed, allowed=mask)
    # Penalize concentrated error in each block as well as mean reconstruction
    # error. Independent budgets let us keep each group's own best draw.
    unique = {b: i for i, b in enumerate(dict.fromkeys(blocks))}
    tags = {tag: i for i, tag in enumerate(dict.fromkeys(groups))}
    ids = np.asarray([tags[tag] for tag in groups])
    bucket = torch.tensor([unique[b] for b in blocks])
    owner = torch.tensor([tags[tag] for tag, _ in unique])
    cost = torch.from_numpy(risk)

    def objective(decision):
        per_matrix = (cost * decision).sum(1)
        per_block = cost.new_zeros(len(unique)).index_add(0, bucket, per_matrix)
        return cost.new_zeros(len(tags)).index_add(0, owner, per_block + .018*per_block.square())

    best = seed.copy()
    values = objective(torch.nn.functional.one_hot(torch.from_numpy(seed), sizes.shape[1])).numpy()
    initial = float(values.sum())
    if not dp.parts:
        return best, initial, initial, 0

    def improve(choice, residual):
        take = residual < values
        if take.any():
            picked = take[ids]
            best[picked] = choice[picked]
            values[take] = residual[take]

    rng = torch.Generator().manual_seed(314159)
    logits = dp.retract(-cost*3.)
    moments = torch.zeros_like(logits), torch.zeros_like(logits)
    for i in range(steps):
        phase = i/max(1, steps-1)
        leaf = logits.detach().requires_grad_(True)
        choice, decision = quant_rco.sample(leaf, .01**phase, dp, rng)
        scores = objective(decision)
        improve(choice, scores.detach().numpy())
        grad, = torch.autograd.grad(scores.sum(), leaf)
        logits, moments = dp.update(logits, grad, moments, i+1, .55-.38*phase)
    choice = dp(-logits.log_softmax(1))
    improve(choice, objective(torch.nn.functional.one_hot(torch.from_numpy(choice), sizes.shape[1])).numpy())
    # The Gemma allocator also refines the best hard draw with the local
    # derivative of the nonlinear block objective and the same exact budgets.
    for _ in range(8):
        hard = torch.nn.functional.one_hot(torch.from_numpy(best), sizes.shape[1]).double().requires_grad_()
        grad, = torch.autograd.grad(objective(hard).sum(), hard)
        choice = dp(grad)
        before = float(values.sum())
        improve(choice, objective(torch.nn.functional.one_hot(torch.from_numpy(choice), sizes.shape[1])).numpy())
        if float(values.sum()) >= before:
            break
    dp.report(labels, np.ones(len(labels), dtype=np.int64), best)
    return best, initial, float(values.sum()), steps


def allocate(rows, profile, budget, mode):
    """Assign one *measured* encoding per tensor. Budget excludes fixed tensors."""
    profile = canonical(profile)
    if profile not in (*WIDE_PROFILES, "Q4_K_M") or mode not in _STEPS:
        raise ValueError(f"Unexpected RCO profile or mode: {profile}, {mode}")
    budget = operator.index(budget)
    keys = sorted(rows)
    plan, group_bytes = {}, defaultdict(int)
    spent = minimum = steps = 0
    initial = objective = 0.
    strategy = "empty"
    if keys:
        kinds, sizes, mask, risk, blocks, groups = _table(rows, keys, profile)
        minimum = int(sizes.min(1).sum())
        seed, strategy = _seed(sizes, mask, risk, budget)
        # Small repeated softmax operations run faster on a single CPU thread.
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            best, initial, objective, steps = _optimize(
                sizes, mask, risk, blocks, groups, seed, _STEPS[mode])
        finally:
            torch.set_num_threads(previous)
        if not mask[np.arange(len(keys)), best].all():
            raise ValueError("RCO picked an unavailable encoding")
        for i, key in enumerate(keys):
            plan[key] = kinds[best[i]]
            group_bytes[groups[i]] += int(sizes[i,best[i]])
        spent = sum(group_bytes.values())
        if spent > max(budget, minimum):
            raise ValueError("RCO exceeded its feasible byte budget")
    return plan, dict(profile=profile, mode=mode, budget_bytes=budget, bytes=spent,
                      minimum_bytes=minimum, overshoot_bytes=max(0, spent-budget),
                      group_bytes=dict(group_bytes), seed=strategy, steps=steps,
                      initial_proxy=initial, best_proxy=objective)
