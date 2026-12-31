# SPDX-License-Identifier: AGPL-3.0-or-later
"""Process-local cache of immutable, repeatedly read quantization teachers.

Do not import torch here on startup: the quantization launcher chooses its
backend after parsing the CLI. The same session serves prefetch workers.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import threading
import time

_MIB = 1024**2
_ACTIVE = None


def _budget():
    from .layer_cache import _host_memory

    mem = _host_memory()
    # Leave room for file mappings, token buffers, pinned rings and the OS.
    reserve = max(2048*_MIB, min(8192*_MIB, mem.ullTotalPhys//8))
    free = min(mem.ullAvailPhys - mem.ullTotalPhys//10, mem.ullAvailPageFile) - reserve
    return mem.ullTotalPhys//3, free


def enabled():
    return _ACTIVE is not None and not _ACTIVE.closed


class _Cache:
    def __init__(self, limit):
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="bf16-pack")
        self.limit = limit
        self.pages = {}
        self.seen = set()
        self.skipped = set()
        self.pending = set()
        self.inflight = self.used = self.hits = self.saved = 0
        self.closed = False
        self.check = 0.
        self.free = 0

    def _refresh(self):
        now = time.monotonic()
        if now < self.check:
            return
        self.check = now + 0.5
        try:
            cap, self.free = _budget()
        except (OSError, AttributeError):
            cap, self.free = 0, 0
        self.limit = min(self.limit, cap)
        # Evict from the end to keep a stable prefix even during repeated scans.
        self._evict(max(self.inflight-self.free, self.used-self.limit))

    def _evict(self, deficit):
        while self.pages and deficit > 0:
            key, item = self.pages.popitem()
            self.used -= item.nbytes
            self.free += item.nbytes
            deficit -= item.nbytes
            self.skipped.add(key)

    def lookup(self, key, n):
        with self.lock:
            if self.closed:
                return None, False
            self._refresh()
            item = self.pages.get(key)
            if item is not None:
                self.hits += 1
                self.saved += item.raw_nbytes - item.nbytes
                return item, False
            if key not in self.seen:
                self.seen.add(key)
                return None, False
            if (key in self.skipped or key in self.pending
                    or n + self.inflight > 512*_MIB
                    or n + self.inflight + self.used > self.limit
                    or 2*(n + self.inflight) > self.free):
                return None, False
            self.inflight += n
            self.pending.add(key)
            return None, True

    def finish(self, key, n, item=None):
        with self.lock:
            self.inflight -= n
            self.pending.remove(key)
            if self.closed:
                return
            self._refresh()
            if (item is None or self.used + item.nbytes > self.limit
                    or self.free < self.inflight + item.nbytes):
                self.skipped.add(key)
                return
            self.pages[key] = item
            self.used += item.nbytes
            self.free -= item.nbytes

    def encode(self, key, host):
        # The source owns its CPU storage (or its own COW file mapping).
        # No staging slots or GPU tensors are given to the worker.
        from .bf16_codec import Packed, pack_host

        result = None
        try:
            candidate = pack_host(host)
            if isinstance(candidate, Packed):
                result = candidate
        except (OSError, ValueError, RuntimeError, MemoryError) as exc:
            print(f"* BF16 · skipped cache entry ({exc})", flush=True)
        finally:
            self.finish(key, host.nbytes, result)

    def close(self):
        with self.lock:
            self.closed = True
            self.pages.clear()
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.hits:
            print(f"* BF16 · {self.hits:,} cache hits · {self.saved/_MIB:.1f} MiB "
                  "less encoded payload over repeated reads", flush=True)


def prioritize(need, measure):
    """Keep optional weights from pushing mandatory buffers to a slower tier."""
    room = measure()
    cache = _ACTIVE
    if room >= need or cache is None:
        return room
    with cache.lock:
        if not cache.pages:
            return room
        cache._evict(need-room)
        cache.check = 0.
    # A background transfer may still own an evicted entry.
    return measure()


def release():
    """Release optional pages on entering a low-memory path."""
    cache = _ACTIVE
    if cache is not None:
        with cache.lock:
            cache.pages.clear()
            cache.used = cache.limit = 0


@contextmanager
def cache_session():
    global _ACTIVE
    if _ACTIVE is not None or os.getenv("HERETIC_BF16_CACHE", "").lower().strip() in {"0", "off", "false", "no"}:
        yield
        return
    try:
        limit = int(os.getenv("HERETIC_BF16_CACHE_MIB", "2147483647")) * _MIB
    except ValueError:
        limit = 0
    if limit <= 0:
        yield
        return
    cache = _ACTIVE = _Cache(limit)
    try:
        yield
    finally:
        _ACTIVE = None
        cache.close()


def read_weight(key, load, device, *, upload=None, nbytes):
    """Return None on first use or bypass so the original loader stays in control."""
    cache = _ACTIVE
    if cache is None or nbytes < 65536 or nbytes % 512 or nbytes > 512*_MIB:
        return None
    import torch
    from . import bf16_codec as codec
    from .memory_tiers import try_buffer

    device = torch.device(device)
    if device.type != "cuda" or not codec.enabled():
        return None
    item, admit = cache.lookup(key, nbytes)
    if item is not None:
        packed_upload = getattr(getattr(upload, "__self__", None), "upload_packed", None)
        if packed_upload is not None:
            return packed_upload(item)
        if upload is not None:
            return upload(codec.cpu_view(item))
        return item.to(device, non_blocking=True)
    if not admit:
        return None
    submitted = False
    try:
        host = try_buffer(load)
        if host is None:
            return None
        if (host.nbytes != nbytes or host.device.type != "cpu" or host.requires_grad
                or host.dtype != torch.bfloat16 or not host.is_contiguous()):
            return None
        cache.pool.submit(cache.encode, key, host)
        submitted = True
        return upload(host) if upload is not None else host.to(device, non_blocking=True)
    finally:
        if not submitted:
            cache.finish(key, nbytes)
