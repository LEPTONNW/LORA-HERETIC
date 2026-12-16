# SPDX-License-Identifier: AGPL-3.0-or-later
"""Freeze the evaluation protocol on first bind, including Fast-only jobs."""
import os

VERSION = "aligned-v1"
FIRST_ADAPTIVE = "adaptive-fast-v1"
FAST_VERSION = "adaptive-fast-v2"


def compare_fast():
    return adaptive() and os.environ.get("HERETIC_GSQ_FAST_COMPARE") == "1"


def adaptive():
    return os.environ.get("HERETIC_GSQ_ADAPTIVE") == "1"


def channel_weights(moment):
    """Keep at least 95% of the input second moment before the small-channel floor."""
    import torch

    h = moment.float().clamp_min(1e-14)
    h = h / h.mean()
    if not adaptive():
        return h.clamp(0.025, 64)
    # For sorted h, the sum clipped above c is max_k(prefix[k] - k*c, 0).
    # Solve for the smallest per-matrix cap satisfying the mass constraint.
    ordered = h.sort(descending=True).values
    prefix = ordered.cumsum(0)
    k = torch.arange(1, h.numel() + 1, dtype=h.dtype, device=h.device)
    cap = ((prefix - .05 * prefix[-1]) / k).amax().clamp_min(64)
    return torch.minimum(h.clamp_min(.025), cap)


def aligned():
    # A worker started before the upgrade has no flag.
    return os.environ.get("HERETIC_GSQ_ALIGNED") == "1"
