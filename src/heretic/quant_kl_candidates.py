# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bounded, deterministic proposals from the trained stage-06 KL neighborhoods."""
from __future__ import annotations

from collections import defaultdict
from heapq import nsmallest
from operator import index

import torch

PENALTIES = (0., .25, .5, .75, 1., 1.25, 1.5)
MAX_SWAPS = 3
MAX_CANDIDATES = 32  # Including the unchanged parent.


def _move(key, fmt, current, groups, sizes):
    try:
        label = groups[key] if groups is not None else "all"
        before = index(sizes[key, current[key]])
        after = index(sizes[key, fmt])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unknown KL candidate matrix, format or byte cost: {key} / {fmt}") from exc
    if not isinstance(label, str) or not label or min(before, after) <= 0:
        raise ValueError(f"Invalid KL group or byte cost for {key}")
    return label, after - before


def validate(changes, current, groups, sizes):
    """Use actual integer payloads. Opposite errors in distinct groups cannot cancel."""
    delta = defaultdict(int)
    for key, fmt in changes.items():
        label, amount = _move(key, fmt, current, groups, sizes)
        delta[label] += amount
    for label, amount in delta.items():
        if amount:
            raise ValueError(f"KL candidate changed group {label} by {amount:+d} bytes")


def _exchanges(moves, seen):
    # Options can come from opposite neighborhoods, even when neither
    # direction alone can fund a change. Never assign one matrix twice.
    for amount, upgrades in moves.items():
        if amount <= 0 or -amount not in moves:
            continue
        for up, gain in upgrades.items():
            for down, other in moves[-amount].items():
                if up[0] != down[0] and frozenset((up, down)) not in seen:
                    yield -(gain + other), up, down


def propose(plans, dps, states, current, groups, sizes):
    """Return sparse HF-name overrides. The caller scores these on the actual model.

    Column zero is always the parent. GroupDP solves each label independently,
    so a single penalized pass provides a standalone solution for every group.
    Only the caller's prefiltered legal neighbors participate in exchanges.
    """
    result = {"parent": {}}
    seen = {frozenset()}
    moves = defaultdict(lambda: defaultdict(dict))
    partials = defaultdict(list)

    def add(tag, changes):
        signature = frozenset(changes.items())
        if signature in seen or len(result) >= MAX_CANDIDATES:
            return
        validate(changes, current, groups, sizes)
        result[tag] = changes
        seen.add(signature)

    for number, (plan, dp, state) in enumerate(zip(plans, dps, states, strict=True), 1):
        if not plan or state is None or state.get("logits") is None:
            continue
        logits = torch.as_tensor(state["logits"], dtype=dp.costs.dtype, device="cpu").detach()
        if (logits.shape != (len(plan), 2) or dp.costs.shape != logits.shape
                or not torch.isfinite(logits).all()):
            raise ValueError(f"Invalid KL optimizer coordinates for dp{number}")
        labels = {}
        for (key, fmt), gain in zip(plan.items(), (logits[:, 1] - logits[:, 0]).tolist(), strict=True):
            label, amount = _move(key, fmt, current, groups, sizes)
            labels[key] = label
            # Log-odds relative to retaining this matrix. Boundary formats can
            # occur in both plans: use the strongest signal, never count twice.
            if amount:
                options = moves[label][amount]
                options[key, fmt] = max(gain, options.get((key, fmt), gain))

        scores = -logits.log_softmax(1)
        for penalty in PENALTIES:
            values = scores.clone()
            values[:, 1] += penalty
            decision = dp(values)
            changed = {key: fmt for (key, fmt), use in zip(plan.items(), decision, strict=True)
                       if use and fmt != current[key]}
            if not penalty:
                add(f"dp{number}", changed)
            split = defaultdict(dict)
            for key, fmt in changed.items():
                split[labels[key]][key] = fmt
            for label, part in split.items():
                partials[penalty].append((f"dp{number}-{label}-{penalty:g}", part))

    # Reserve a few places for local trades before filling the pool with
    # larger DP solutions. Equal scores are ordered by HF key and format.
    for label, options in moves.items():
        best = nsmallest(MAX_SWAPS, _exchanges(options, seen))
        for rank, (_, up, down) in enumerate(best, 1):
            add(f"swap-{label}-{rank}", dict((up, down)))
    # Round-robin across directions and groups before increasing the penalty.
    for penalty in PENALTIES:
        for tag, part in partials[penalty]:
            add(tag, part)
    return result
