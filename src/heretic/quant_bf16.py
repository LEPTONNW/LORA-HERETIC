# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared admission for immutable BF16 decoder matrices in quantization jobs."""
from __future__ import annotations

import math

import torch


def cached_matrix(store, name, device, *, upload=None, safe=False, mapped=None):
    """Return None to keep the caller's original I/O path, including GGUF pairs."""
    if (safe or store is None or torch.device(device).type != "cuda"
            or not name.startswith("model.language_model.layers.")):
        return None
    signature = getattr(store, "signature", None)
    if not isinstance(signature, str) or not signature:
        return None
    entry = store.entries[name]
    if entry.dtype != "BF16" or len(entry.shape) != 2:
        return None
    from .layer_stream import Entry

    # PackedEntry also inherits Entry and reports logical BF16 byte offsets.
    # Reusing those bytes as the reference would invalidate teacher scores.
    if type(entry) is not Entry or entry.length != math.prod(entry.shape)*2:
        return None
    from .bf16_cache import enabled, read_weight

    if not enabled():
        return None
    # Checkpoint.signature includes config, tokenizer, shard headers and mtimes.
    # Include the frozen entry and current file identity as well: the paired
    # store may substitute entries after the Checkpoint was first constructed.
    stat = entry.file.stat()
    key = ("quant-bf16", signature, name, entry, stat.st_dev, stat.st_ino,
           stat.st_size, stat.st_mtime_ns)

    def load():
        if mapped is not None:
            return mapped(name)
        return entry.load(torch.device("cpu"), torch.bfloat16, None)

    return read_weight(key, load, device, upload=upload, nbytes=entry.length)
