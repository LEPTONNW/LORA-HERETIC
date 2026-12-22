# SPDX-License-Identifier: AGPL-3.0-or-later
"""Best-effort placement of disposable buffers, never of durable checkpoints."""
from __future__ import annotations

import torch


def try_buffer(make):
    """Release a failed allocation's traceback before trying a smaller tier."""
    try:
        return make()
    except (MemoryError, torch.cuda.OutOfMemoryError):
        pass
    except RuntimeError as exc:
        if not any(s in str(exc).lower() for s in (
            "out of memory", "not enough memory", "can't allocate memory",
            "failed to allocate memory", "cuda_error_out_of_memory",
        )):
            raise
    return None


def allocate_rows(count, batch, make):
    """Partial slabs must end on batch boundaries, even after an OOM."""
    while count:
        slab = try_buffer(lambda: make(count))
        if slab is not None:
            return slab
        count = count // (2 * batch) * batch
    return None
