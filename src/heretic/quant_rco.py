# SPDX-License-Identifier: AGPL-3.0-or-later
"""Constrained assignment updates following arXiv:2605.00649v3, Algorithm 1."""
from __future__ import annotations

import torch


def transport(vector, logits, costs):
    p = logits.softmax(1)
    normal = p * (costs - (p*costs).sum(1, keepdim=True))
    return vector - normal * ((normal*vector).sum()/normal.square().sum().clamp_min(1e-30))


def retract(logits, costs, budget, allowed):
    def shift(t):
        return (logits + costs*t).masked_fill(~allowed, -1e10)

    def residual(t):
        return float((shift(t).softmax(1)*costs).sum()) - budget

    lo, hi = -1., 1.
    for _ in range(60):
        if residual(lo) <= 1e-9 and residual(hi) >= -1e-9:
            break
        lo, hi = 2*lo, 2*hi
    else:
        raise ValueError("No feasible continuous RCO budget")
    for _ in range(80):
        mid = (lo+hi)/2
        err = residual(mid)
        if abs(err) <= 1e-10:
            break
        if err > 0:
            hi = mid
        else:
            lo = mid
    if abs(err) > 1e-8 or not torch.isfinite(logits).all():
        raise ValueError("Invalid RCO projection")
    return shift(mid)


def sample(logits, temp, dp, rng):
    # Both paths use the exact same draw. DP minimizes its input.
    noise = -torch.empty_like(logits).exponential_(generator=rng).clamp_min_(1e-30).log_()
    perturbed = (logits + noise)/temp
    choice = dp(-perturbed.detach())
    soft = perturbed.softmax(1)
    hard = torch.nn.functional.one_hot(torch.as_tensor(choice), soft.shape[1]).to(soft)
    return choice, hard + (soft - soft.detach())


def update(logits, gradient, moments, costs, budget, allowed, step, lr):
    # Bias-corrected Adam after tangent projection. Transport only m after retraction.
    grad = transport(gradient, logits, costs)
    m, v = moments
    m = m.lerp(grad, .1)
    v = v.lerp(grad.square(), .001)
    delta = (m/(1-.9**step)) / ((v/(1-.999**step)).sqrt() + 1e-8)
    new = retract(logits-lr*delta, costs, budget, allowed)
    return new, (transport(m, new, costs), v)
