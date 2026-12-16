# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pause an HQ+ block only at a coherent optimizer boundary."""
from __future__ import annotations

import hashlib
import os
import threading
from contextlib import contextmanager

import torch

_lock = threading.Lock()
_pause = threading.Event()
_active = False


def defer_pause():
    with _lock:
        if _active:
            _pause.set()
        return _active


def requested():
    return _pause.is_set()


def check_pause():
    if _pause.is_set():
        raise KeyboardInterrupt


@contextmanager
def pausable(enabled):
    global _active
    if not enabled:
        yield
        return
    with _lock:
        _pause.clear()
        _active = True
    try:
        yield
    finally:
        with _lock:
            _active = False
            pending = _pause.is_set()
            _pause.clear()
    # Do not turn an I/O or checksum failure into a successful pause.
    if pending:
        raise KeyboardInterrupt


def _arrays(groups):
    for pool in groups:
        for key in sorted(pool):
            yield pool[key]


def _pieces(tensor):
    if not tensor.is_contiguous():
        raise ValueError("Non-contiguous GSQ+ optimizer state")
    yield from tensor.detach().view(-1).view(torch.uint8).split(16*2**20)


def _payload(groups, proposed):
    yield from _arrays(groups)
    if proposed:
        for key in sorted(proposed):
            yield torch.from_numpy(proposed[key].data)


def reserve(job, groups, packed):
    from .disk_guard import checkpoint_room
    if not job:
        return checkpoint_room(0)
    previous = job.state.get("plus_progress") or {}
    path = job.path(f"lion{1-previous.get('slot', 1)}.bin")
    credit = path.stat().st_size if path.is_file() else 0
    size = sum(t.nbytes for t in _payload(groups, packed))
    return checkpoint_room(max(0, size-credit))


def save(job, index, step, groups, proposed, **metrics):
    """Use the inactive slot until the file and its digest have been committed."""
    from .disk_guard import save_payload
    previous = job.state.get("plus_progress") or {}
    slot = 1-previous.get("slot", 1)
    path = job.path(f"lion{slot}.bin")
    size = sum(t.nbytes for t in _payload(groups, proposed))
    print(f"GSQ+ · saving block {index+1} · step {step} · {size/2**30:.2f} GiB", flush=True)
    digest = None
    def write(target):
        nonlocal digest
        digest = hashlib.sha256()
        with target.open("wb") as f:
            for t in _payload(groups, proposed):
                for part in _pieces(t):
                    data = memoryview(part.cpu().numpy())
                    f.write(data)
                    digest.update(data)
            f.flush()
            os.fsync(f.fileno())
    save_payload(job, path, size, write)
    progress = dict(layer=index, step=step, slot=slot, sha256=digest.hexdigest(),
                    has_candidate=bool(proposed), **metrics)
    job.save(f"GSQ+ {index+1} · Lion {step}", plus_progress=progress)
    if previous:
        release(job, previous)


def release(job, progress):
    if progress:
        with job.path(f"lion{progress['slot']}.bin").open("r+b") as f:
            f.truncate(0)


@torch.no_grad()
def restore(job, index, groups, packed):
    from dataclasses import replace
    progress = job.state.get("plus_progress") if job else None
    if not progress:
        return None, None
    if progress["layer"] != index or progress["slot"] not in (0, 1):
        raise ValueError("Incompatible GSQ+ block checkpoint")
    proposed = ({k: replace(p, data=p.data.copy()) for k, p in packed.items()}
                if progress["has_candidate"] else None)
    digest = hashlib.sha256()
    from .disk_guard import payload
    with payload(job, job.path(f"lion{progress['slot']}.bin")).open("rb") as f:
        for t in _payload(groups, proposed):
            for part in _pieces(t):
                data = bytearray(f.read(part.numel()))
                if len(data) != part.numel():
                    raise EOFError("Incomplete GSQ+ state")
                digest.update(data)
                part.copy_(torch.frombuffer(data, dtype=torch.uint8))
        if f.read(1) or digest.hexdigest() != progress["sha256"]:
            raise ValueError("Invalid GSQ+ state checksum")
    print(f"GSQ+ · resume block {index+1} · Lion {progress['step']}", flush=True)
    return progress, proposed
