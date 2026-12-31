# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bounded, asynchronous, byte-exact Qwen4 expert staging on Windows."""

import ctypes
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from threading import get_ident
from time import monotonic

import psutil
import torch

from .bf16_codec import DecodePipeline, Packed, enabled, restore_into, transfer_bytes


def stage_packed(dst, item):
    """Use the front of a BF16 slot, leaving its unused tail untouched."""
    if item.raw_nbytes != dst.nbytes or item.nbytes > dst.nbytes:
        raise ValueError("Invalid packed Qwen4 expert page size")
    if (dst.device.type != "cpu" or item.data.device.type != "cpu"
            or not dst.is_contiguous() or not item.data.is_contiguous() or item.data.nbytes != item.nbytes):
        raise ValueError("Invalid packed host storage")
    ctypes.memmove(dst.data_ptr(), item.data.data_ptr(), item.nbytes)


def _upload(host, targets, slots, packed, pipeline=None):
    """Run on the existing H2D stream. Every consumer still sees a BF16 page."""
    if not packed:
        torch.ops.heretic_qwen4.send_pages.default(host, targets, slots)
        return
    if pipeline is not None and pipeline.window(host, targets, slots, packed):
        return
    raw_targets, raw_slots = [], []
    for target, slot in zip(targets, slots, strict=True):
        item = packed.get(slot)
        if item is not None:
            pinned = host[slot].view(torch.uint8)[:item.nbytes]
            if pipeline is None:
                restore_into(item, target, staged=pinned)
            else:
                restore_into(item, target, staged=pinned, pipeline=pipeline)
        else:
            raw_targets.append(target)
            raw_slots.append(slot)
    if raw_targets:
        torch.ops.heretic_qwen4.send_pages.default(host, raw_targets, raw_slots)


def _stage(done, dst, rows, slots, reads, readers):
    # Only the prior DMA reader of this host window needs to finish. Never
    # synchronize the device or the decoder stream on the Python model owner.
    if not done.query():
        done.synchronize()
    if rows:
        rows = [row.data if isinstance(row, Packed) else row for row in rows]
        torch.ops.heretic_qwen4.stage_pages.default(dst, rows, slots)
    if reads:
        from .qwen4_experts import _read_row

        # Each worker owns its file cursors for one layer only. In particular,
        # parallel seeks must never share a handle with another worker or the
        # synchronous fallback. Each read lands in the assigned pinned row.
        worker = get_ident()
        if worker not in readers:
            readers[worker] = ({}, ExitStack())
        files, stack = readers[worker]
        for slot, row, split in reads:
            raw = memoryview(dst[slot].view(torch.uint8).numpy())
            _read_row(files, stack, row.gate_up, row.index, raw[:split])
            _read_row(files, stack, row.down, row.index, raw[split:])


def _stage_retained(done, dst, rows, slots, reads, readers, retain):
    from .qwen4_experts import pack_page

    _stage(done, dst, rows, slots, reads, readers)
    # No cache mutations on workers. Keep the original pinned bytes valid for
    # fallback, and never return an alias of a slot to the persistent cache.
    return {row.index: pack_page(dst[slot]) for slot, row, _ in reads if row.index in retain}


class _Window:
    """The model thread alone may change placement and start CUDA copies."""

    def __init__(self, ring, index, layer, ids):
        self.ring = ring
        self.index = index
        self.ids = ids
        block = ring.host.view(3, -1)[index]
        self.host = block[:ring.width * layer.size].view(ring.width, layer.size)
        self.done = ring.ready[index]
        self.sources = {}
        self.reads = {}
        self.direct = False
        self.targets = []
        self.slots = []
        self.packed = {}
        self.prepacked = {}
        self.jobs = []
        self.dest_keys = []
        cache = layer.pool.cache
        for slot, idx in enumerate(ids):
            key = layer.pages[idx]
            if key in cache.gpu or (layer.local is not None and idx in layer.local):
                continue
            source = cache.ram.get(key)
            if source is not None:
                self.sources[idx] = (slot, source)
            else:
                self.reads[idx] = (slot, key[0], 2 * layer.up_size)
        self.positions = {idx: slot for slot, idx in enumerate(ids)}
        self.retain = set()
        if self.reads and layer.pool.pack_ram and not layer.pool.reference_mode and enabled():
            candidates = [idx for idx in self.reads if layer.tier[idx] == 1]
            if candidates:
                # Bound speculative packing to at most this window's actual
                # room. _load rechecks placement and room before admission.
                limit = layer.pool.room(False) // layer.page_bytes
                self.retain.update(candidates[:limit])

    def start(self, readers):
        # Keep references to immutable RAM rows until the workers have left.
        # Different tasks never write the same pinned row.
        slots, rows = [], []
        for slot, source in self.sources.values():
            slots.append(slot)
            rows.append(source)
        reads = list(self.reads.values())
        if not rows and not reads:
            return
        chunks = min(self.ring.active_workers, max(len(rows), len(reads)))
        for i in range(chunks):
            args = (self.done, self.host, rows[i::chunks], slots[i::chunks], reads[i::chunks], readers)
            if self.retain:
                self.jobs.append(self.ring.executor.submit(_stage_retained, *args, self.retain))
            else:
                self.jobs.append(self.ring.executor.submit(_stage, *args))
        self.ring.staged += len(rows)

    def join(self, *, first):
        # Exclude the unavoidable first read of each layer when measuring
        # whether the CPU workers are keeping up with the GPU.
        if self.jobs and not first:
            self.ring.observed += 1
            self.ring.late += any(not job.done() for job in self.jobs)
        for job in self.jobs:
            result = job.result()
            if result:
                self.prepacked.update(result)
        self.ring.file_staged += len(self.reads)

    def reserve(self, idx, source):
        # An all-resident window never touches host memory. Only wait if an
        # anticipated GPU hit disappeared and must now be staged synchronously.
        if not self.jobs and not self.done.query():
            self.done.synchronize()
        slot = self.positions[idx]
        if source is None:
            return self.host[slot], idx in self.reads
        entry = self.sources.get(idx)
        return self.host[slot], entry is not None and entry[1] is source

    def enqueue(self, idx, key, dest, packed=None):
        if dest is None:
            dest = torch.empty(self.host.shape[1], device=self.ring.device, dtype=torch.bfloat16)
        slot = self.positions[idx]
        if packed is not None:
            self.packed[slot] = packed
        self.slots.append(slot)
        self.targets.append(dest)
        self.dest_keys.append(key)
        return dest

    def flush(self, compute):
        if not self.targets:
            return None
        # A destination may have been recycled after an earlier projection.
        # A single dependency protects all destinations in this window.
        stream = self.ring.stream
        stream.wait_stream(compute)
        with torch.cuda.stream(stream), torch.inference_mode():
            try:
                _upload(self.host, self.targets, self.slots, self.packed, getattr(self.ring, "decoder", None))
            finally:
                self.done.record(stream)
        self.ring.submissions += 1
        return self.done

    def release(self, compute):
        if self.direct:
            self.ring.reusable[self.index].record(compute)
            self.direct = False

    def transfer(self, layer, files, stack, compute, busy, *, first=False):
        self.join(first=first)
        # Never evict a hit in a window not yet consumed by the decoder.
        busy.update(self.ids)
        pool = layer.pool
        if (len(self.sources) + len(self.reads) == len(self.ids) and layer.local is None
                and not pool.checking and not pool.has_loan(layer.cache_index, self.ids)
                and not any(layer.tier[i] == 2 for i in self.ids)
                and not any(layer.tier[i] == 1 for i in self.reads)):
            # Temporary rows leave the cache unchanged. Keep the exact same
            # destination addresses for already captured projection graphs.
            src = self.host[:len(self.ids)]
            dst = self.ring.device_windows[self.index].view(-1)[:src.numel()].view_as(src)
            packed = {slot: item for slot, item in self.sources.values() if isinstance(item, Packed)}
            stream = self.ring.stream
            # These slots never enter the persistent cache. It is sufficient
            # to wait only for the last reader of this particular slot.
            stream.wait_event(self.ring.reusable[self.index])
            with torch.cuda.stream(stream), torch.inference_mode():
                try:
                    if packed:
                        _upload(src, dst.unbind(), range(len(self.ids)), packed, getattr(self.ring, "decoder", None))
                    else:
                        dst.copy_(src, non_blocking=True)
                finally:
                    self.done.record(stream)
            if pool._headroom:
                pool._misses.update((layer.cache_index, idx) for idx in self.ids)
            self.direct = True
            self.ring.direct_windows += 1
            pool.on_host += len(self.sources)
            pool.from_file += len(self.reads)
            pool.cache.file_bytes += len(self.reads) * layer.page_bytes
            pool.async_pages += len(self.ids)
            pool.transfer_bytes += ((len(self.ids) - len(packed)) * layer.page_bytes
                                    + sum(transfer_bytes(item) for item in packed.values()))
            pool.packed_pages += len(packed)
            self.ring.submissions += 1
            return dst.unbind(), self.done
        try:
            pages = [page for page, _ in layer._load(
                self.ids, files, stack, self.ring, compute, busy, staged=self,
            )]
            return pages, self.flush(compute)
        except BaseException:
            # A failed read or submission must never expose a partially
            # populated cache entry on the next retry.
            cache = layer.pool.cache
            for key, dest in zip(self.dest_keys, self.targets):
                if cache.gpu.get(key) is dest:
                    cache.gpu.pop(key)
                if layer.local is not None and layer.local.get(key[0].index) is dest:
                    layer.local.pop(key[0].index)
            layer.invalidate_residency()
            raise


class TripleTransfers:
    """Three pinned windows for RAM staging, H2D and computation."""

    def __init__(self, device, size, slots, workers=2):
        self.device = device
        self.slots = slots
        self.width = slots // 3
        self.host = torch.empty((slots, size), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        self.stream = torch.cuda.Stream(device=device)
        self.decoder = DecodePipeline()
        # Allocate on the writer stream so the very first DMA cannot race a
        # former owner on the compute stream. The GPU ring is bounded by the
        # same slots * page_bytes budget as the three pinned host windows.
        with torch.cuda.stream(self.stream):
            self.device_windows = torch.empty((3, self.width, size), device=device, dtype=torch.bfloat16)
        self.ready = [torch.cuda.Event() for _ in range(3)]
        self.reusable = [torch.cuda.Event() for _ in range(3)]
        self.staged = self.submissions = 0
        self.file_staged = self.direct_windows = 0
        self.executor = None
        self.set_workers(workers)

    def set_workers(self, workers):
        self.workers = workers
        self.max_workers = min(self.slots, 6, max(1, (os.cpu_count() or workers) - 2))
        self._resize(min(workers, self.max_workers))
        self.observed = self.late = 0
        self.next_poll = monotonic() + 1

    def _resize(self, workers):
        if self.executor is not None:
            if workers == self.active_workers:
                return
            # Only resize at a layer boundary after all futures have drained.
            self.executor.shutdown(wait=True)
        self.active_workers = workers
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="Qwen4-RAM")

    def _adapt(self):
        if self.observed < 64 or monotonic() < self.next_poll:
            return
        self.next_poll = monotonic() + 1
        try:
            busy = psutil.cpu_percent(interval=None) >= 90 or psutil.virtual_memory().available < 1024**3
        except (OSError, psutil.Error):
            busy = False
        if busy or self.late * 50 < self.observed:
            floor = 1 if busy else min(self.workers, self.max_workers)
            self._resize(max(floor, self.active_workers - 1))
        elif self.late * 4 >= self.observed:
            self._resize(min(self.max_workers, self.active_workers + 1))
        self.observed = self.late = 0

    def fetch(self, layer, active, files, stack, protected, on_staged):
        self._adapt()
        compute = torch.cuda.current_stream(self.device)
        busy = set(protected)
        queue = deque()
        readers = {}
        offset = 0
        # Protect the backing storage if pressure recovery destroys this ring
        # while projections on a non-default decoder stream are still queued.
        self.device_windows.record_stream(compute)
        stack.callback(compute.wait_stream, self.stream)

        def drain():
            try:
                for window in queue:
                    window.release(compute)
            finally:
                # Even on a CUDA error no worker may still own a pinned row
                # when this ring is returned to the next pass.
                jobs = [job for window in queue for job in window.jobs if not job.done()]
                if jobs:
                    wait(jobs)
                for _, handles in readers.values():
                    handles.close()

        stack.callback(drain)

        def prepare(index):
            nonlocal offset
            if offset >= len(active):
                return
            ids = active[offset:offset + self.width]
            offset += len(ids)
            window = _Window(self, index, layer, ids)
            queue.append(window)
            window.start(readers)

        for index in range(3):
            prepare(index)
        if not queue:
            if on_staged is not None:
                on_staged()
            return
        current = queue[0].transfer(layer, files, stack, compute, busy, first=True)
        if on_staged is not None:
            on_staged()
        while queue:
            # Never hold back a ready projection for an unfinished SSD read.
            # When the next window is ready, queue its DMA ahead as usual.
            following = None
            if len(queue) > 1 and all(job.done() for job in queue[1].jobs):
                following = queue[1].transfer(layer, files, stack, compute, busy)
            pages, ready = current
            if ready is not None:
                compute.wait_event(ready)
            yield pages
            queue[0].release(compute)
            if len(queue) > 1 and following is None:
                following = queue[1].transfer(layer, files, stack, compute, busy)
            finished = queue.popleft()
            busy.difference_update(finished.ids)
            prepare(finished.index)
            del finished
            current = following
