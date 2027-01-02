# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bounded, lossless BF16 staging during Qwen4 W4A16 refinement."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

import torch

from .layer_stream import CHUNK
from .quant_sampling import GIB, device_room, host_room
from .qwen4_pack import experts


class Pipeline:
    """Only immutable shared weights and one future teacher layer can be cached."""

    def __init__(self, runtime, layers):
        self.device = runtime.device
        self.pages = []
        for i in range(layers):
            pair = {}
            for suffix in ("gate_up_proj", "down_proj"):
                key = experts(i)+"."+suffix
                entry = runtime.store.entries.get(key)
                if entry is not None and entry.dtype == "BF16":
                    pair[key] = entry
            self.pages.append(pair)
        self.fixed = {}
        self.fixed_bytes = 0
        self.next_bytes = max(sum(x.length for x in p.values()) for p in self.pages)
        self.pending = None
        self.ready = {}
        self.decoder = None
        self.stop = Event()
        self.worker = None
        self.buffers = None
        self.stream = None
        self.disabled = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop.set()
        if self.worker is not None:
            self.worker.shutdown(wait=True, cancel_futures=True)
        self.pending = self.decoder = self.buffers = None
        self.ready.clear()
        self.clear()

    def clear(self):
        self.fixed.clear()
        self.fixed_bytes = 0
        self.limit = 0

    def plan(self, *, long_context=False):
        # Leave space for activations, unpacking, the running layer, KL tiles
        # and the desktop. Never treat Windows shared GPU memory as free VRAM.
        room = device_room(self.device, 80) + self.fixed_bytes
        workspace = (14 if long_context else 9)*GIB
        limit = min(6*GIB, max(0, room - self.next_bytes - workspace))
        if limit < self.fixed_bytes:
            self.clear()
        self.limit = limit
        self.prefetch = (not self.disabled and self.next_bytes > 0
                         and room >= workspace+self.next_bytes and host_room(90) > 256<<20)
        if self.prefetch and self.worker is None:
            try:
                self.stream = torch.cuda.Stream(device=self.device)
                self.buffers = [torch.empty(CHUNK, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
                self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="w4a16-read")
            except (MemoryError, RuntimeError) as exc:
                self.disabled = True
                self.prefetch = False
                self.buffers = None
                print(f"Refine · using synchronous reads ({exc})", flush=True)

    def __call__(self, key, w):
        if ".mlp.experts." in key or ".ngram_embedding." in key:
            return
        size = w.numel()*w.element_size()
        if key not in self.fixed and self.fixed_bytes + size <= self.limit:
            self.fixed[key] = w
            self.fixed_bytes += size

    def load_complete(self, key, dims, device, dtype):
        if self.decoder is not None:
            value = self.decoder.load_complete(key, dims, device, dtype)
            if value is not None:
                return value
        value = self.ready.pop(key, None)
        if value is None:
            value = self.fixed.get(key)
        if value is not None and value.dtype == dtype:
            return value

    def _read(self, index):
        result = {}
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream), torch.no_grad():
            events = [None, None]
            slot = 0
            try:
                for key, entry in self.pages[index].items():
                    if self.stop.is_set():
                        return {}
                    data = torch.empty(entry.shape, dtype=torch.bfloat16, device=self.device)
                    dst = data.flatten().view(torch.uint8)
                    if dst.numel() != entry.length:
                        raise ValueError(f"Unexpected BF16 tensor size: {key}")
                    with entry.reader() as src:
                        src.seek(entry.offset)
                        for start in range(0, entry.length, CHUNK):
                            if self.stop.is_set():
                                return {}
                            if events[slot] is not None:
                                events[slot].synchronize()
                            length = min(CHUNK, entry.length-start)
                            buf = self.buffers[slot][:length]
                            view = memoryview(buf.numpy())
                            while view:
                                n = src.readinto(view)
                                if not n:
                                    raise EOFError(f"Incomplete BF16 tensor: {key}")
                                view = view[n:]
                            dst[start:start+length].copy_(buf, non_blocking=True)
                            events[slot] = self.stream.record_event()
                            slot ^= 1
                    result[key] = data
                return result
            finally:
                # Never release/reuse pinned buffers until the DMA has finished.
                self.stream.synchronize()

    @contextmanager
    def layer(self, i, decoder):
        if decoder is None and self.pending is not None:
            index, task = self.pending
            self.pending = None
            if index != i:
                raise RuntimeError("Out-of-order BF16 prefetch")
            try:
                self.ready = task.result()
                for value in self.ready.values():
                    value.record_stream(torch.cuda.current_stream(self.device))
            except torch.cuda.OutOfMemoryError:
                self.ready = {}
                self.disabled = True
                self.prefetch = False
                self.clear()
                print("Refine · CUDA memory pressure · switching to synchronous reads", flush=True)
        self.decoder = decoder
        try:
            yield self
        finally:
            self.decoder = None
            self.ready.clear()

    def start_next(self, index):
        if (self.prefetch and index < len(self.pages) and self.pages[index]
                and device_room(self.device, 80) > self.next_bytes + 3*GIB):
            self.pending = index, self.worker.submit(self._read, index)
