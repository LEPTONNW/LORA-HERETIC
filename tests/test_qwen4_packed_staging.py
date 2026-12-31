# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic Qwen4 page ownership, cache admission and transport checks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from io import BytesIO
from threading import get_ident
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import torch

from heretic import qwen4_experts as experts, qwen4_staging as staging
from heretic import bf16_codec


@dataclass(frozen=True)
class _Entry:
    file: str
    data: bytes
    shape: tuple
    dtype = "BF16"
    offset = 0

    @property
    def length(self):
        return len(self.data)

    def reader(self):
        return BytesIO(self.data)


class _Packed:
    """Only used to exercise transport paths independent of the real codec."""

    def __init__(self, row):
        bits = row.view(torch.int16)
        assert (bits >> 8 == 63).all()
        self.data = bits.to(torch.uint8)
        self.raw_nbytes, self.nbytes = row.nbytes, self.data.nbytes
        self.shape = row.shape

    def to(self, device, *, non_blocking=False):
        return (self.data.to(torch.int16) + 0x3f00).view(torch.bfloat16).to(device)


def _layer():
    idx = torch.arange(6*384, dtype=torch.int32).view(6, 384)
    raw = ((idx*17 % 251) + 0x3f00).to(torch.int16).view(torch.bfloat16)
    up = raw[:, :256].contiguous().view(6, 16, 16)
    down = raw[:, 256:].contiguous().view(6, 16, 8)
    items = {k: _Entry(k, v.view(torch.uint8).numpy().tobytes(), v.shape)
             for k, v in (("x.gate_up_proj", up), ("x.down_proj", down))}
    cache = NS(device=torch.device("cpu"), safe_mode=False, file_bytes=0, ram={}, gpu={},
               config=NS(vram_limit_mib=None, ram_limit_mib=None), block_reserve=0)
    pool = experts.ExpertPool(cache)
    pool.room = lambda *_args, **_kwargs: 2**20
    layer = experts.PagedExperts(NS(gate_up_proj=up, down_proj=down, act_fn=torch.nn.functional.silu),
                                 items, "x", pool)
    return layer, raw


class PackedExpertTests(TestCase):
    def setUp(self):
        self.layer, self.raw = _layer()
        self.pool = self.layer.pool
        self.cache = self.pool.cache
        self.uploads = []

        def restore(item, target, *, staged=None):
            if staged is not None:
                self.assertEqual(staged.numel(), item.nbytes)
                self.assertTrue(torch.equal(item.data, staged))
                self.uploads.append(target.data_ptr())
            target.copy_(item.to(target.device))

        def stage_rows(dst, rows, slots):
            for row, slot in zip(rows, slots, strict=True):
                dst[slot].view(torch.uint8)[:row.nbytes].copy_(row.view(torch.uint8))

        def send_rows(src, targets, slots):
            for dst, slot in zip(targets, slots, strict=True):
                dst.copy_(src[slot])

        self.enterContext(patch.object(torch.ops, "heretic_qwen4", NS(
            stage_pages=NS(default=stage_rows), send_pages=NS(default=send_rows))))
        self.enterContext(patch.object(torch.cuda, "stream", side_effect=lambda *_: nullcontext()))
        self.enterContext(patch.object(staging, "enabled", return_value=True))
        for module in (experts, staging):
            self.enterContext(patch.multiple(module, Packed=_Packed, restore_into=restore,
                                             transfer_bytes=lambda item: item.nbytes))
        self.enterContext(patch.multiple(experts, pack_host=_Packed, enabled=lambda: True,
                                        cpu_view=lambda item: item.to("cpu")))
        self.ring = NS(width=4, host=torch.zeros(12, 384, dtype=torch.bfloat16),
                       device_windows=torch.zeros(3, 4, 384, dtype=torch.bfloat16),
                       active_workers=2, device=torch.device("cpu"), ready=[Mock()]*3,
                       reusable=[Mock()]*3, stream=Mock(), executor=self.enterContext(ThreadPoolExecutor(2)),
                       direct_windows=0, submissions=0, staged=0, file_staged=0)

    def _window(self, ids):
        window = staging._Window(self.ring, 0, self.layer, ids)
        readers = {}
        try:
            window.start(readers)
            window.join(first=True)
        finally:
            for _, stack in readers.values():
                stack.close()
        return window

    def test_direct_mixed_window_only_copies_valid_bytes(self):
        for i in (0, 2):
            self.cache.ram[self.layer.pages[i]] = _Packed(self.raw[i])
        self.cache.ram[self.layer.pages[1]] = self.raw[1]
        window = self._window([0, 1, 2, 3])
        with ExitStack() as stack:
            pages, ready = window.transfer(self.layer, {}, stack, Mock(), set(), first=True)
        self.assertTrue(window.direct)
        self.assertEqual(self.uploads, [pages[0].data_ptr(), pages[2].data_ptr()])
        self.assertTrue(torch.equal(torch.stack(pages).view(torch.int16), self.raw[:4].view(torch.int16)))
        self.assertEqual(self.pool.transfer_bytes, 3*self.layer.page_bytes)
        self.assertEqual((self.pool.packed_pages, self.pool.on_host, self.pool.from_file), (2, 3, 1))
        ready.record.assert_called_once_with(self.ring.stream)
        self.assertFalse(self.cache.gpu)
        window.release(Mock())
        self.ring.reusable[0].record.assert_called_once()

    def test_file_to_packed_ram_to_resident_and_raw_reuse(self):
        layer = self.layer
        layer.tier[:2] = 1
        self.pool.room = lambda gpu, **_: 1024*1024 if gpu else layer.page_bytes + layer.page_bytes//2
        with ExitStack() as stack:
            window = self._window([0, 1])
            rows, _ = window.transfer(layer, {}, stack, Mock(), set(), first=True)
            self.assertEqual(len(self.cache.ram), 2)
            self.assertTrue(torch.equal(torch.stack(rows), self.raw[:2]))
            self.ring.host.zero_()
            layer.tier[0] = 2
            self.cache.gpu[layer.pages[4]] = torch.zeros_like(self.raw[4])
            victim = self.cache.gpu[layer.pages[4]]
            layer.cold = [layer.pages[4]]
            window = self._window([0, 1])
            rows, _ = window.transfer(layer, {}, stack, Mock(), set(), first=True)
            self.assertIs(self.cache.gpu[layer.pages[0]], victim)
            self.assertNotIn(layer.pages[0], self.cache.ram)
            self.assertNotIn(layer.pages[4], self.cache.gpu)
            self.assertTrue(torch.equal(torch.stack(rows), self.raw[:2]))
            self.assertEqual(len(self.uploads), 4)
            self.assertEqual(self.pool.transfer_bytes, 2*layer.page_bytes)
            self.pool.checking = True
            rows = [page for page, _ in layer._load([0, 1], {}, stack, None, None, set())]
            self.assertTrue(torch.equal(torch.stack(rows), self.raw[:2]))
            self.assertEqual(self.pool.transfer_bytes, 3*layer.page_bytes)
            self.assertEqual(self.pool.on_gpu, 1)

    def test_transfer_failure_cannot_leave_stale_resident(self):
        layer = self.layer
        layer.tier[0] = 2
        self.cache.ram[layer.pages[0]] = _Packed(self.raw[0])
        window = self._window([0])
        with patch.object(staging, "restore_into", side_effect=RuntimeError("copy failed")), ExitStack() as stack:
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                window.transfer(layer, {}, stack, Mock(), set(), first=True)
        self.assertNotIn(layer.pages[0], self.cache.gpu)
        window.done.record.assert_called_once_with(self.ring.stream)

    def test_pack_oom_fallback_never_caches_pinned_alias(self):
        self.layer.tier[0] = 1
        with patch.object(experts, "pack_host", side_effect=MemoryError), ExitStack() as stack:
            window = self._window([0])
            rows, _ = window.transfer(self.layer, {}, stack, Mock(), set(), first=True)
        self.ring.host.zero_()
        self.assertTrue(torch.equal(self.raw[0], rows[0]))
        self.assertTrue(torch.equal(self.raw[0], self.cache.ram[self.layer.pages[0]]))
        self.assertEqual(self.pool.transfer_bytes, self.layer.page_bytes)
        self.assertEqual(self.pool.packed_pages, 0)

    def test_workers_pack_only_retained_rows_and_recheck_budget(self):
        self.layer.tier[1] = 1
        owner = get_ident()
        calls = []

        def encode(row):
            calls.append(get_ident())
            return _Packed(row)

        with patch.object(experts, "pack_host", side_effect=encode), ExitStack() as stack:
            window = self._window([0, 1, 2])
            self.assertEqual(window.prepacked.keys(), {1})
            self.pool.room = lambda *_args, **_kwargs: 0
            rows, _ = window.transfer(self.layer, {}, stack, Mock(), set(), first=True)
        self.assertEqual(len(calls), 1)
        self.assertNotIn(owner, calls)
        self.assertFalse(self.cache.ram)
        self.assertTrue(torch.equal(torch.stack(rows), self.raw[:3]))

    def test_host_quota_uses_measured_bytes_only(self):
        self.pool._host_budget = 8*1024
        self.pool._capacity, self.pool._layers = 128, 4
        self.pool.gpu_slots = 10
        self.pool._host_sample(512)
        self.assertEqual(self.pool.ram_slots, 16)
        self.assertEqual(self.pool.gpu_slots, 10)


class NativeExpertCodecTests(TestCase):
    @skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_mixed_ring_and_promotion(self):
        from heretic.qwen4_dispatch import dispatcher

        if not bf16_codec.enabled() or not bf16_codec._native() or dispatcher() is None:
            self.skipTest("Requires native BF16 and expert dispatcher")
        device = torch.device("cuda:0")
        rng = torch.Generator().manual_seed(106)
        bits = torch.randn(10, 256*192, generator=rng, dtype=torch.bfloat16).view(torch.int16)
        bits[:, :1024] = torch.arange(1024, dtype=torch.int32).mul_(777).short()
        up = bits[:, :256*128].contiguous().view(10, 128, 256).view(torch.bfloat16)
        down = bits[:, 256*128:].contiguous().view(10, 256, 64).view(torch.bfloat16)
        values = {k: _Entry(k, v.view(torch.uint8).numpy().tobytes(), v.shape)
                  for k, v in (("x.gate_up_proj", up), ("x.down_proj", down))}
        cache = NS(device=device, safe_mode=False, file_bytes=0, ram={}, gpu={},
                   config=NS(vram_limit_mib=None, ram_limit_mib=None), block_reserve=0)
        pool = experts.ExpertPool(cache)
        pool.room = lambda *_args, **_kwargs: 16*1024**2
        layer = experts.PagedExperts(NS(gate_up_proj=up, down_proj=down, act_fn=torch.nn.functional.silu),
                                    values, "x", pool)
        ring = pool.transfers = staging.TripleTransfers(device, layer.size, 6)
        self.addCleanup(ring.executor.shutdown)
        ids = list(range(len(bits)))
        layer.tier[::2] = 1

        def fetch():
            with torch.inference_mode(), ExitStack() as stack:
                result = [p.view(torch.int16).clone() for window in layer._fetch(ids, {}, stack) for p in window]
            self.assertTrue(torch.equal(torch.stack(result).cpu(), bits))

        fetch()
        self.assertEqual(pool.packed_pages, 5)
        self.assertEqual(len(cache.ram), 5)
        self.assertLess(pool.transfer_bytes, 10*layer.page_bytes)
        fetch()
        self.assertEqual(ring.direct_windows, 5)
        # A full batch can be decoded in one grid with different source
        # lengths and a nonconsecutive ordering of output addresses.
        with torch.inference_mode():
            batch = {i: bf16_codec.pack_host(bits[i].view(torch.bfloat16)) for i in range(4)}
            host = torch.empty((4, layer.size), dtype=torch.bfloat16, pin_memory=True)
            for i, item in batch.items():
                staging.stage_packed(host[i], item)
            order = [2, 3, 0, 1]
            for n in (2, 3, 4, 3, 4):
                target = torch.empty((n, layer.size), dtype=torch.bfloat16, device=device)
                self.assertTrue(ring.decoder.window(host, target.unbind(), order[:n],
                                                    {i:batch[i] for i in order[:n]}))
                self.assertTrue(torch.equal(target.cpu().view(torch.int16), bits[order[:n]]))
        layer.tier[0] = 2
        fetch()
        self.assertEqual(cache.gpu[layer.pages[0]].dtype, torch.bfloat16)
        self.assertNotIn(layer.pages[0], cache.ram)
        fetch()

    def test_qwen4_size_native_roundtrip_and_original_expert_math(self):
        if not bf16_codec.enabled() or not bf16_codec._native():
            self.skipTest("Optional Windows BF16 codec unavailable")
        rng = torch.Generator().manual_seed(2026)
        up = torch.randn(2, 1024, 2048, generator=rng, dtype=torch.bfloat16)
        down = torch.randn(2, 2048, 512, generator=rng, dtype=torch.bfloat16)
        values = {k: _Entry(k, v.view(torch.uint8).numpy().tobytes(), v.shape)
                  for k, v in (("x.gate_up_proj", up), ("x.down_proj", down))}
        cache = NS(device=torch.device("cpu"), safe_mode=False, file_bytes=0, ram={}, gpu={},
                   config=NS(vram_limit_mib=None, ram_limit_mib=None), block_reserve=0)
        pool = experts.ExpertPool(cache)
        pool.room = lambda *_args, **_kwargs: 32*1024**2
        layer = experts.PagedExperts(NS(gate_up_proj=up, down_proj=down, act_fn=torch.nn.functional.silu),
                                    values, "x", pool)
        layer._rank = Mock()
        layer.tier.fill(1)
        x = torch.randn(2, 2048, generator=rng, dtype=torch.bfloat16)
        ids = torch.tensor([[0,1],[1,0]])
        weights = torch.tensor([[.75,.25],[.125,.875]],dtype=torch.bfloat16)
        with torch.inference_mode():
            with patch.object(experts, "enabled", return_value=False):
                baseline = layer(x, ids, weights)
            cache.ram.clear()
            pool.reset_stats()
            ring = NS(width=2, host=torch.empty(6, layer.size, dtype=torch.bfloat16),
                      active_workers=2, device=cache.device, ready=[Mock()]*3,
                      stream=Mock(), executor=self.enterContext(ThreadPoolExecutor(2)),
                      direct_windows=0, submissions=0, staged=0, file_staged=0)
            window = staging._Window(ring, 0, layer, [0, 1])
            readers = {}
            try:
                window.start(readers)
                with patch.object(torch.cuda, "stream", return_value=nullcontext()), ExitStack() as stack:
                    rows, _ = window.transfer(layer, {}, stack, Mock(), set(), first=True)
            finally:
                for _, handles in readers.values():
                    handles.close()
            self.assertEqual(window.prepacked.keys(), {0,1})
            self.assertEqual(pool.packed_pages, 2)
            self.assertEqual(pool.transfer_bytes, sum(p.nbytes for p in cache.ram.values()))
            pool.reset_stats()
            actual = layer(x, ids, weights)
            self.assertTrue(torch.equal(baseline.view(torch.int16), actual.view(torch.int16)))
            self.assertEqual(pool.packed_pages, 2)
            self.assertEqual(layer.page_bytes, 6*1024**2)
            for i, key in enumerate(layer.pages):
                page = cache.ram[key]
                self.assertIsInstance(page, bf16_codec.Packed)
                self.assertLess(page.nbytes, layer.page_bytes)
                self.assertEqual(len(page.spans), 1)
                slot = torch.empty(layer.size, dtype=torch.bfloat16)
                staging.stage_packed(slot, page)
                self.assertTrue(torch.equal(slot.view(torch.uint8)[:page.nbytes], page.data))
                target = torch.empty_like(slot)
                staging._upload(slot[None,:], [target], [0], {0: page})
                raw = torch.cat([up[i].flatten(), down[i].flatten()])
                self.assertTrue(torch.equal(target.view(torch.int16), raw.view(torch.int16)))
                self.assertTrue(torch.equal(rows[i].view(torch.int16), raw.view(torch.int16)))
            self.assertEqual(pool.transfer_bytes, sum(p.nbytes for p in cache.ram.values()))
            layer.tier[1] = 2
            self.assertTrue(torch.equal(layer(x, ids, weights).view(torch.int16), baseline.view(torch.int16)))
            self.assertNotIn(layer.pages[1], cache.ram)
            self.assertEqual(cache.gpu[layer.pages[1]].dtype, torch.bfloat16)
            pool.checking = True
            self.assertTrue(torch.equal(layer(x, ids, weights).view(torch.int16), baseline.view(torch.int16)))
