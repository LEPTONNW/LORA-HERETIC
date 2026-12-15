# SPDX-License-Identifier: AGPL-3.0-or-later
"""Joint logit/scale updates on legal GGML IQ lattice codes, one row tile at a time."""
from __future__ import annotations

from functools import lru_cache

import torch


@lru_cache(maxsize=2)
def _neighbours(bits):
    from nv31 import tables

    grid, _ = tables(bits)
    distances = torch.cdist(grid, grid)
    distances.fill_diagonal_(float("inf"))
    return grid, distances.topk(8, largest=False).indices.int()


def expand_codes(pair, neighbours, count):
    """Keep both initializer choices (including sign flips), then distinct neighbours."""
    if count not in (4, 5, 6, 8):
        raise ValueError("IQ code search needs 4, 5, 6 or 8 choices")
    near = neighbours[pair[:, 0] & 1023] | (pair[:, :1] & ~1023)
    # One extra neighbour suffices, since the nearest table excludes the base.
    tail = near[:, :count-2]
    extra = torch.where(tail == pair[:, 1:2], near[:, count-2:count-1], tail)
    return torch.cat((pair, extra), 1)


def vectors(grid, codes, sub, scales):
    """Decode magnitudes, sign bits and fixed sub-block multipliers."""
    width = grid.shape[1]
    shifts = torch.arange(10, 10+width, device=codes.device, dtype=torch.int32)
    signs = 1 - 2 * ((codes.unsqueeze(-1) >> shifts) & 1)
    values = grid[codes & 1023] * signs
    step = (2 * sub.float() + 1) * scales[:, None]
    values.view(*step.shape, -1, codes.shape[1], width).mul_(step[:, :, None, None, None])
    return values


def _gradient(error, h, z):
    # Same objective as iq31.loss. The factor 2 is absorbed by both learning rates.
    return .84 * ((error.to(z.dtype) @ z.T) @ z).float() / len(z) + .16 * error * h


def _loss(error, h, z):
    return (.84 * (error.to(z.dtype) @ z.T).float().square().mean(1)
            + .16 * (error.square() * h).sum(1))


@torch.no_grad()
def optimize(w, h, z, values, scales, steps, *, expired=None, patience=3):
    """Analytic gradients through soft assignments and the shared 256-weight scale.

    Monitor *packed* scale precision and hard codes. Keep the lowest-loss row
    across checkpoints, including the untouched initializer at step zero.
    """
    n, choices, width = values.shape
    rows = len(w)
    if steps < 1 or w.numel() != n*width or w.shape[1] % 256:
        raise ValueError("Invalid IQ tile")
    base = values[:, 0].reshape_as(w)
    original = best = _loss(base-w, h, z)
    best_idx = torch.zeros(n, device=w.device, dtype=torch.long)
    best_scale = scales.clone()
    # Centering avoids large common terms in the categorical gradient.
    direction = values - values[:, :1]
    energy = (direction.square().view(rows, -1, choices, width)
              * h.view(1, -1, 1, width)).sum(-1).reshape(n, choices)
    metric = energy[:, 1:].mean(1, keepdim=True).clamp_min_(1e-20)
    logits = (-.6 * energy / metric).clamp_min_(-5)
    logits[:, 0] += 1.25
    ratio = torch.ones_like(scales)
    stagnant = 0
    last = float(original.sum())
    for k in range(1, steps+1):
        phase = (k-1) / max(1, steps-1)
        temp = 1.1 * (.22/1.1)**phase
        noise = -torch.empty_like(logits).exponential_().clamp_min_(1e-20).log_()
        p = (logits / temp + .65*noise).softmax(1)
        unit = (p.unsqueeze(-1)*values).sum(1).reshape(-1, 256)
        q = (unit * ratio[:, None]).view_as(w)
        grad = _gradient(q-w, h, z).view(-1, 256)
        # One gradient evaluated at the same soft reconstruction for both variables.
        d_choice = (direction * (grad * ratio[:, None]).view(n, 1, width)).sum(-1)
        d_logit = p * (d_choice - (p*d_choice).sum(1, keepdim=True)) / temp
        curvature = (unit.square().view_as(w)*h).view(-1, 256).sum(1).clamp_min_(1e-20)
        d_scale = (grad*unit).sum(1)/curvature
        logits.sub_((d_logit / metric).clamp_(-1, 1), alpha=2.5-1.5*phase)
        logits.clamp_(-8, 8)
        ratio.sub_(d_scale.clamp_(-.1, .1), alpha=.4).clamp_(.85, 1.15)
        if k % 16 and k != steps:
            continue
        idx = logits.argmax(1)
        rounded = (scales*ratio).half().float().clamp_min_(2**-24)
        hard = values.gather(1, idx[:, None, None].expand(-1, 1, width)).view(-1, 256)
        hard = (hard * (rounded/scales)[:, None]).view_as(w)
        score = _loss(hard-w, h, z)
        if not torch.isfinite(score).all():
            raise ValueError("Non-finite joint IQ reconstruction")
        take = (score < best)[:, None]
        best_idx = torch.where(take, idx.view(rows, -1), best_idx.view(rows, -1)).flatten()
        best_scale = torch.where(take, rounded.view(rows,-1), best_scale.view(rows,-1)).flatten()
        best = torch.minimum(score, best)
        current = float(best.sum())
        stagnant = stagnant+1 if current >= last*(1-1e-5) else 0
        last = current
        if stagnant >= patience or (expired is not None and expired()):
            break
    hard = values.gather(1, best_idx[:, None, None].expand(-1, 1, width)).view(-1, 256)
    q = (hard * (best_scale/scales)[:, None]).view_as(w)
    stats = torch.stack([original.sum(), best.sum(), (best < original).sum(), (best_idx != 0).sum()])
    return q, best_idx, best_scale, stats, k


def choose_rows(w, fast, proposed, h, z, validation):
    """Keep packed rows intact. A zero-output row cannot justify an update."""
    def measure(q):
        error = q - w
        loss = _loss(error, h, z)
        mse = (error.to(validation.dtype) @ validation.T).float().square().mean(1)
        return loss, mse

    power = (w.to(validation.dtype) @ validation.T).float().square().mean(1)
    before, base_mse = measure(fast)
    after, new_mse = measure(proposed)
    if not all(torch.isfinite(v).all() for v in (before, base_mse, power)):
        raise ValueError("Invalid Fast reference")
    denominator = power.clamp_min(1e-20)
    use = ((power > 0) & (after < before)
           & (new_mse / denominator < base_mse / denominator)
           & torch.isfinite(after) & torch.isfinite(new_mse))
    return use, before, torch.where(use, after, before)


def encode(w, h, z, bits, policy, *, validation=None):
    """Compare the same two encoders during sensitivity, export and KL options."""
    if not policy.get("guard"):
        return _joint(w, h, z, bits, policy)
    if validation is None or not len(validation):
        raise ValueError("Missing validation activations for guarded IQ")
    from iq31 import iq

    fast, raw_fast, stats = iq(w, h, z, bits)
    if policy.get("fast_reference"):
        return fast, raw_fast, stats, 0
    # Joint draws must not shift the Fast RNG stream for the next tile.
    with torch.random.fork_rng(devices=[w.device] if w.is_cuda else []):
        proposed, raw, _, steps = _joint(w, h, z, bits, policy)
    use, before, after = choose_rows(w, fast, proposed, h, z, validation)
    selected = torch.where(use[:, None], proposed, fast)
    packed = torch.where(use[:, None], raw.reshape(len(w), -1),
                         raw_fast.reshape(len(w), -1)).reshape_as(raw)
    # Count changed packed 256-weight blocks separately from selected rows.
    changed = (packed != raw_fast).any(1).sum()
    stats = torch.stack([before.sum(), after.sum(), use.sum(), changed])
    return selected, packed, stats, steps


def _joint(w, h, z, bits, policy):
    from nv31 import initial
    from iq31 import iqbytes

    base, delta, pair, scales, sub = initial(w, h, bits)
    del delta
    if policy["steps"] == 0:
        # Raw DP control, before the learned IQ code/scale updates.
        loss = _loss(base-w, h, z).sum()
        stats = torch.stack((loss, loss, loss.new_zeros(()), loss.new_zeros(())))
        prob = torch.zeros(len(pair), device=w.device)
        return base, iqbytes(bits, pair, scales, sub, prob), stats, 0
    grid, neighbours = _neighbours(bits)
    codes = expand_codes(pair, neighbours, policy["choices"])
    values = vectors(grid, codes, sub, scales)
    q, idx, scales, stats, steps = optimize(
        w, h, z, values, scales, policy["steps"], expired=policy["expired"])
    pair[:, 0] = codes.gather(1, idx[:, None]).flatten()
    prob = torch.zeros(len(pair), device=w.device)
    return q, iqbytes(bits, pair, scales, sub, prob), stats, steps
