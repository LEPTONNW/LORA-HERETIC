# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bounded, asynchronous, byte-exact Qwen4 expert staging on Windows."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait

import torch


def _stage(done, dst, rows, slots):
    # Only the prior DMA reader of this host window needs to finish. Never
    # synchronize the device or the decoder stream on the Python model owner.
    if not done.query():
        done.synchronize()
    if rows:
        torch.ops.heretic_qwen4.stage_pages.default(dst, rows, slots)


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
        self.targets = []
        self.slots = []
        self.jobs = []
        self.dest_keys = []
        cache = layer.pool.cache
        for slot, idx in enumerate(ids):
            key = layer.pages[idx]
            source = cache.ram.get(key)
            if source is not None and key not in cache.gpu:
                self.sources[idx] = (slot, source)
        self.positions = {idx: slot for slot, idx in enumerate(ids)}

    def start(self):
        # Keep references to immutable RAM rows until the workers have left.
        # Different tasks never write the same pinned row.
        slots, rows = [], []
        for slot, source in self.sources.values():
            slots.append(slot)
            rows.append(source)
        if not rows:
            return
        chunks = min(self.ring.workers, len(rows))
        for i in range(chunks):
            self.jobs.append(self.ring.executor.submit(
                _stage, self.done, self.host, rows[i::chunks], slots[i::chunks],
            ))
        self.ring.staged += len(rows)

    def join(self):
        for job in self.jobs:
            job.result()
        if not self.jobs and not self.done.query():
            self.done.synchronize()

    def reserve(self, idx, source):
        slot = self.positions[idx]
        entry = self.sources.get(idx)
        return self.host[slot], entry is not None and entry[1] is source

    def enqueue(self, idx, key, dest):
        if dest is None:
            dest = torch.empty(self.host.shape[1], device=self.ring.device, dtype=torch.bfloat16)
        self.slots.append(self.positions[idx])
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
                torch.ops.heretic_qwen4.send_pages.default(self.host, self.targets, self.slots)
            finally:
                self.done.record(stream)
        self.ring.submissions += 1
        return self.done

    def transfer(self, layer, files, stack, compute, busy):
        self.join()
        # Never evict a hit in a window not yet consumed by the decoder.
        busy.update(self.ids)
        pool = layer.pool
        if (len(self.sources) == len(self.ids) and layer.local is None
                and not pool.checking and not any(layer.tier[i] == 2 for i in self.ids)):
            # Temporary rows leave the cache unchanged. One contiguous upload
            # is sufficient. Promoted pages always own separate allocations.
            src = self.host[:len(self.ids)]
            dst = torch.empty_like(src, device=self.ring.device)
            stream = self.ring.stream
            stream.wait_stream(compute)
            with torch.cuda.stream(stream), torch.inference_mode():
                try:
                    dst.copy_(src, non_blocking=True)
                finally:
                    self.done.record(stream)
            if pool._headroom:
                pool._misses.update((layer.cache_index, idx) for idx in self.ids)
            pool.on_host += len(self.ids)
            pool.async_pages += len(self.ids)
            pool.transfer_bytes += src.nbytes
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
        self.ready = [torch.cuda.Event() for _ in range(3)]
        self.staged = self.submissions = 0
        self.executor = None
        self.set_workers(workers)

    def set_workers(self, workers):
        if self.executor is not None:
            if self.workers == workers:
                return
            self.executor.shutdown(wait=True)
        self.workers = workers
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="Qwen4-RAM")

    def fetch(self, layer, active, files, stack, protected, on_staged):
        compute = torch.cuda.current_stream(self.device)
        busy = set(protected)
        queue = deque()
        offset = 0
        stack.callback(compute.wait_stream, self.stream)

        def drain():
            jobs = [job for window in queue for job in window.jobs if not job.done()]
            if jobs:
                wait(jobs)

        stack.callback(drain)

        def prepare(index):
            nonlocal offset
            if offset >= len(active):
                return
            ids = active[offset:offset + self.width]
            offset += len(ids)
            window = _Window(self, index, layer, ids)
            queue.append(window)
            window.start()

        for index in range(3):
            prepare(index)
        if not queue:
            if on_staged is not None:
                on_staged()
            return
        current = queue[0].transfer(layer, files, stack, compute, busy)
        if on_staged is not None:
            on_staged()
        while queue:
            following = (queue[1].transfer(layer, files, stack, compute, busy)
                         if len(queue) > 1 else None)
            pages, ready = current
            if ready is not None:
                compute.wait_event(ready)
            yield pages
            finished = queue.popleft()
            busy.difference_update(finished.ids)
            prepare(finished.index)
            del finished
            current = following
