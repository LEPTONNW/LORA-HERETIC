# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic byte-exact Qwen4 asynchronous storage and ring checks."""

from contextlib import ExitStack
from io import BytesIO
from threading import Event, get_ident
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import torch

from heretic.qwen4_dispatch import dispatcher
from heretic.qwen4_experts import ExpertPool, PagedExperts
from heretic.qwen4_staging import TripleTransfers, _Window, _stage


class _Entry:
    """Two synthetic shards with a nonzero header and short, seekable reads."""

    def __init__(self, file, data):
        self.file, self.shape, self.length = file, data.shape, data.nbytes
        self.offset, self.dtype = 11, "BF16"
        self.raw = bytes(self.offset) + data.view(torch.uint8).numpy().tobytes()
        self.handles = []

    def reader(self):
        class ShortRead(BytesIO):
            def readinto(self, target):
                return super().readinto(target[:151])

        handle = ShortRead(self.raw)
        self.handles.append((get_ident(), handle))
        return handle


def _synthetic_layer(count=41):
    # Include arbitrary NaNs, subnormals and signed zeros as integer payloads.
    bits = torch.arange(count * 384, dtype=torch.int32).mul_(6151).short().reshape(count, -1)
    up = bits[:, :256].contiguous().view(count, 16, 16)
    down = bits[:, 256:].contiguous().view(count, 16, 8)
    cache = NS(gpu={}, ram={}, safe_mode=False, file_bytes=0, config=NS(vram_limit_mib=None))
    pool = ExpertPool(cache)
    pool.room = lambda *args, **kwargs: 2**30
    entries = {"a.gate_up_proj": _Entry("up", up), "a.down_proj": _Entry("down", down)}
    layer = PagedExperts(NS(act_fn=None, gate_up_proj=up, down_proj=down), entries, "a", pool)
    return layer, bits, list(entries.values())


class StagingTests(TestCase):
    def test_independent_file_cursors_and_pinned_reuse(self):
        layer, bits, entries = _synthetic_layer()
        ring = TripleTransfers.__new__(TripleTransfers)
        ring.slots, ring.width = 12, 4
        ring.executor = None
        ring.set_workers(2)
        self.addCleanup(ring.executor.shutdown)
        ring.host = torch.empty((12, layer.size), dtype=torch.bfloat16)
        ring.ready = [Mock(query=Mock(return_value=False)) for _ in range(3)]
        ring.staged = ring.file_staged = 0
        ids = [30, 0, 25, 4, 17, 9, 3, 8, 39, 37, 22]
        windows = [_Window(ring, i, layer, ids[i * 4:i * 4 + 4]) for i in range(3)]
        readers = {}
        try:
            for window in windows:
                window.start(readers)
            for window in windows:
                window.join(first=False)
                self.assertTrue(window.done.synchronize.called)
                for idx in window.ids:
                    row, loaded = window.reserve(idx, None)
                    self.assertTrue(loaded)
                    self.assertTrue(torch.equal(row.view(torch.int16), bits[idx]))
        finally:
            for _, stack in readers.values():
                stack.close()
        self.assertEqual(ring.file_staged, len(ids))
        for entry in entries:
            self.assertLessEqual(len(entry.handles), ring.active_workers)
            self.assertTrue(all(owner != get_ident() and f.closed for owner, f in entry.handles))

    def test_worker_budget_under_starvation_and_host_pressure(self):
        ring = TripleTransfers.__new__(TripleTransfers)
        ring.slots = 12
        ring.executor = None
        with patch("heretic.qwen4_staging.os.cpu_count", return_value=16):
            ring.set_workers(2)
        self.addCleanup(lambda: ring.executor.shutdown())
        for cpu, late, expected in ((20, 30, 3), (20, 0, 2), (95, 64, 1)):
            ring.observed, ring.late, ring.next_poll = 64, late, 0
            with (patch("heretic.qwen4_staging.psutil.cpu_percent", return_value=cpu),
                  patch("heretic.qwen4_staging.psutil.virtual_memory", return_value=NS(available=4 * 1024**3))):
                ring._adapt()
            self.assertEqual(ring.active_workers, expected)


@skipUnless(torch.cuda.is_available(), "CUDA unavailable")
class DeviceRingTests(TestCase):
    def setUp(self):
        if dispatcher() is None:
            self.skipTest("native dispatcher unavailable")
        self.layer, self.bits, self.entries = _synthetic_layer()
        self.ring = TripleTransfers(torch.device("cuda:0"), self.layer.size, 6)
        self.layer.pool.transfers = self.ring
        self.addCleanup(lambda: self.ring.executor.shutdown())

    def _fetch(self, ids, *, abort=False):
        results = []
        with ExitStack() as stack:
            for pages in self.layer._fetch(ids, {}, stack):
                results.extend(p.view(torch.int16).clone() for p in pages)
                if abort:
                    raise RuntimeError("abort during consumer")
        return torch.stack(results)

    def test_slot_reuse_and_abort_with_distinct_compute_streams(self):
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        ids = list(range(len(self.bits)))
        expected = []
        for iteration in range(5):
            stream = streams[iteration % 2]
            with torch.cuda.stream(stream):
                if iteration == 1:
                    with self.assertRaisesRegex(RuntimeError, "abort during consumer"):
                        self._fetch(ids, abort=True)
                expected.append((self._fetch(ids), self.bits[ids]))
            ids.reverse()
        torch.cuda.synchronize()
        for actual, bits in expected:
            self.assertTrue(torch.equal(actual.cpu(), bits))
        self.assertGreater(self.ring.direct_windows, 90)
        self.assertEqual(self.layer.pool.cache.file_bytes, self.layer.pool.from_file * self.layer.page_bytes)
        self.assertTrue(all(h.closed for entry in self.entries for _, h in entry.handles))

    def test_ready_projection_does_not_wait_for_later_ssd_read(self):
        launched = Event()

        def slow_second(done, dst, rows, slots, reads, readers):
            if any(row.index >= 2 for _, row, _ in reads):
                if not launched.wait(5):
                    raise AssertionError("first projection blocked by second window")
            _stage(done, dst, rows, slots, reads, readers)

        with patch("heretic.qwen4_staging._stage", side_effect=slow_second), ExitStack() as stack:
            result = []
            for pages in self.layer._fetch([0, 1, 2, 3], {}, stack):
                result.extend(p.view(torch.int16).clone() for p in pages)
                launched.set()
        self.assertTrue(torch.equal(torch.stack(result).cpu(), self.bits[:4]))

    def test_partial_page_error_retry_local_reuse_and_tier_retention(self):
        layer = self.layer
        cache = layer.pool.cache
        original = self.entries[-1].raw
        self.entries[-1].raw = original[:-1]
        with self.assertRaises(EOFError):
            self._fetch([40, 2, 3, 4, 5])
        self.assertFalse(cache.gpu or cache.ram)
        self.assertTrue(all(h.closed for entry in self.entries for _, h in entry.handles))
        self.entries[-1].raw = original
        layer.tier[0] = 1
        layer.tier[1] = 2
        ids = list(range(len(self.bits)))
        for _ in range(2):
            self.assertTrue(torch.equal(self._fetch(ids).cpu(), self.bits))
        self.assertFalse(cache.ram[layer.pages[0]].is_pinned())
        self.assertTrue(torch.equal(cache.ram[layer.pages[0]].view(torch.int16), self.bits[0]))
        self.assertTrue(torch.equal(cache.gpu[layer.pages[1]].view(torch.int16).cpu(), self.bits[1]))
        with layer.reuse():
            self.assertTrue(torch.equal(self._fetch(ids).cpu(), self.bits))
            reads = self.ring.file_staged
            self.assertTrue(torch.equal(self._fetch(ids).cpu(), self.bits))
            self.assertEqual(self.ring.file_staged, reads)
