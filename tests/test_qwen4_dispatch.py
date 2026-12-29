# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic bitwise checks, including an emulated copy stream. No GPU required."""
from collections import namedtuple
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.nn import functional as F

from heretic.qwen4_dispatch import dispatcher
from heretic.qwen4_experts import ExpertPool, PagedExperts, _device_routes
from heretic.qwen4_stream import PagedNGram


def reference(x, ids, weights, up, down):
    out = torch.zeros_like(x)
    for i in range(len(up)):
        pos, tokens = torch.where(ids.T == i)
        if tokens.numel():
            g, v = F.linear(x[tokens], up[i]).chunk(2, dim=-1)
            part = F.linear(F.silu(g) * v, down[i])
            out.index_add_(0, tokens, (part * weights[tokens, pos, None]).to(x.dtype))
    return out


class RouteTests(TestCase):
    def test_native_page_placement_matches_independent_routes(self):
        from heretic.qwen4_schedule import route_plan, unpack_plan

        if dispatcher() is None:
            self.skipTest("MSVC dispatcher not available")
        generator = torch.Generator().manual_seed(1024)
        plan = torch.ops.heretic_qwen4.page_plan.default
        for lanes in (1, 2):
            for count in (4, 256):
                edges = torch.arange(count + 2)
                for p in (0.0, 0.25, 1.0):
                    resident = torch.rand(count, generator=generator) < p
                    ids = [torch.randint(count+1, (8+i, 8), generator=generator) for i in range(lanes)]
                    hosts = [route_plan(lane, resident, edges)[0] for lane in ids]
                    sizes = [lane.numel() for lane in ids]
                    layout = plan(hosts, sizes)
                    union = {}
                    for j, (host, size) in enumerate(zip(hosts, sizes)):
                        active, ends, hits = unpack_plan(host.numpy(), size)
                        active, hits = active.tolist(), hits.tolist()
                        expected = {idx: [ends[i], ends[i+1]-ends[i]] for i, idx in enumerate(active)}
                        hot = [idx for idx, hit in zip(active, hits) if hit]
                        cold = {idx: expected[idx] for idx in active if idx not in hot}
                        union.update(cold)
                        self.assertEqual(layout[1+5*j:5+5*j],
                                         [active, ends, hot, sum((expected[idx] for idx in hot), [])])
                        self.assertEqual(layout[5+5*j],
                                         sum((cold.get(idx, [0, 0]) for idx in layout[0]), []))
                    self.assertEqual(layout[0], list(union))
        with self.assertRaises(RuntimeError):
            plan([torch.tensor([0, -3, 0, 2], dtype=torch.int32)], [2])

    def test_native_staging_preserves_all_bf16_payloads(self):
        if dispatcher() is None:
            self.skipTest("MSVC dispatcher not available")
        stage = torch.ops.heretic_qwen4.stage_pages.default
        bits = torch.arange(-32768, 32768, dtype=torch.int32).short()
        rows = bits.view(torch.bfloat16).reshape(4, -1)
        dst = torch.zeros_like(rows)
        stage(dst, [rows[0], rows[2]], [2, 0])
        stage(dst, [rows[1], rows[3]], [3, 1])
        self.assertTrue(torch.equal(dst[[2, 3, 0, 1]].view(torch.int16).flatten(), bits))
        with self.assertRaises(RuntimeError):
            stage(dst, [rows[0]], [4])
        with self.assertRaises(RuntimeError):
            stage(dst, [rows[1][::2]], [0])

    def test_signed_routes_match_residency_and_skip_sentinel(self):
        from heretic.qwen4_schedule import route_plan, unpack_plan
        ids = torch.tensor([[3, 1, 0], [1, 0, 4], [2, 3, 1]])
        mask = torch.tensor([False, True, True, False])
        meta, coords = route_plan(ids, mask, torch.arange(6))
        active, offsets, hits = unpack_plan(meta.numpy(), ids.numel())
        self.assertEqual(active.tolist(), [0, 1, 2, 3])
        self.assertEqual(hits.tolist(), mask.tolist())
        self.assertEqual(offsets, [0, 2, 5, 6, 8])
        self.assertEqual(ids[coords[1], coords[0]].tolist(), [0, 0, 1, 1, 1, 2, 3, 3, 4])
        for invalid in (-1, 5):
            ids[0, 0] = invalid
            meta, _ = route_plan(ids, mask, torch.arange(6))
            with self.assertRaises(ValueError):
                unpack_plan(meta.numpy(), ids.numel())

    def test_integer_routes_stable_with_padding_and_ties(self):
        generator = torch.Generator().manual_seed(100)
        for n in (1, 8, 73, 1024):
            ids = torch.randint(257, (n, 8), generator=generator)
            ids[0] = torch.tensor([11, 5, 256, 256, 0, 5, 255, 11])
            flat = ids.T.contiguous().reshape(-1)
            counts, coords = _device_routes(flat, torch.arange(258), n)
            expected = np.argsort(flat.numpy(), kind="stable")
            expected = expected[flat.numpy()[expected] != 256]
            np.testing.assert_array_equal(counts, np.bincount(flat.numpy(), minlength=257)[:-1])
            np.testing.assert_array_equal(coords.numpy(), np.stack(np.divmod(expected, n)))
        for bad in (-1, 257):
            with self.assertRaises(ValueError):
                _device_routes(torch.tensor([0, 4, bad]), torch.arange(258), 1)

    @torch.inference_mode()
    def test_native_windows_bitwise(self):
        native = dispatcher()
        if native is None:
            self.skipTest("MSVC dispatcher not available")
        generator = torch.Generator().manual_seed(42)
        rand = lambda *shape: torch.randn(*shape, generator=generator).bfloat16()
        up, down = rand(256, 32, 64), rand(256, 64, 16)
        pages = torch.cat((up.flatten(1), down.flatten(1)), dim=1)
        for n in (1, 8, 100, 513):
            x, weights = rand(n, 64), rand(n, 8)
            ids = torch.rand(n, 256, generator=generator).topk(8, dim=1).indices
            ids[0, 1:3] = 256
            counts, coords = _device_routes(ids.T.contiguous().view(-1), torch.arange(258), n)
            active = np.flatnonzero(counts)
            offsets = [0, *counts[active].cumsum().tolist()]
            expected = reference(x, ids, weights, up, down)
            for width in (1, 2, 4):
                result = torch.zeros_like(x)
                for i in range(0, len(active), width):
                    group = [pages[j] for j in active[i:i+width]]
                    native(result, x, coords, weights, group, offsets[i:i+len(group)+1], 16)
                self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))


class HostRing:
    """Use immediate CPU copies, retaining the production staging and victim logic."""
    def __init__(self, slots, size):
        self.slots, self.slot, self.stream = slots, 0, object()
        self.host = torch.empty(slots, size, dtype=torch.bfloat16)

    def acquire(self, size):
        return self.host[self.slot, :size]

    def submit(self, source, dest, compute):
        self.slot = (self.slot + 1) % self.slots
        return (source.clone() if dest is None else dest.copy_(source)), object()


class WindowTests(TestCase):
    @torch.no_grad()
    def test_prefetched_hit_cannot_be_overwritten_and_can_be_evicted_later(self):
        entry = namedtuple("Entry", "shape length dtype")
        gen = torch.Generator().manual_seed(5)
        up = torch.randn(32, 16, 24, generator=gen).bfloat16()
        down = torch.randn(32, 24, 8, generator=gen).bfloat16()
        original = NS(gate_up_proj=up, down_proj=down, act_fn=F.silu)
        entries = {"m." + k: entry(t.shape, t.nbytes, "BF16")
                   for k, t in (("gate_up_proj", up), ("down_proj", down))}
        x = torch.randn(4, 24, generator=gen).bfloat16()
        weights = torch.randn(4, 8, generator=gen).bfloat16()
        ids = torch.arange(32).view(4, 8)
        for slots in (2, 4, 8):
            cache = NS(device=torch.device("cpu"), gpu={}, ram={}, safe_mode=False,
                       config=NS(ram_limit_mib=None, vram_limit_mib=None))
            pool = ExpertPool(cache)
            layer = PagedExperts(original, entries, "m", pool)
            pool.transfers = HostRing(slots, layer.size)
            pool.dispatch = dispatcher()
            layer._rank = Mock()
            for i, key in enumerate(layer.pages):
                cache.ram[key] = torch.cat((up[i].flatten(), down[i].flatten()))
            victim = layer.pages[0]
            cache.gpu[victim] = cache.ram[victim].clone()
            layer.cold = [victim]
            layer.tier[slots-1] = layer.tier[slots] = 2
            with patch.object(torch.cuda, "current_stream", return_value=Mock()) as stream:
                actual = layer(x, ids, weights)
            self.assertEqual(stream.return_value.wait_stream.call_count, 1)
            self.assertNotIn(victim, cache.gpu)
            self.assertNotIn(layer.pages[slots-1], cache.gpu)
            self.assertIn(layer.pages[slots], cache.gpu)
            self.assertEqual(pool.async_pages, 31)
            self.assertTrue(torch.equal(actual.view(torch.int16),
                                         reference(x, ids, weights, up, down).view(torch.int16)))


class PleTests(TestCase):
    def test_hits_collisions_and_rebinding(self):
        with TemporaryDirectory() as folder:
            def parts(name, rows):
                path = Path(folder) / name
                rows.tofile(path)
                return {i: NS(dtype="BF16", file=path, offset=i * 4 * 8,
                              shape=(4, 4)) for i in range(3)}
            rows = (np.arange(48, dtype=np.uint16) * 1367).reshape(12, 4)
            lookup = PagedNGram(parts("rows", rows), range(3), rows.shape)
            try:
                lookup.reserve(3 * 16)
                batch = torch.tensor([[0, 4, 8], [8, 0, 4]])
                a = lookup(batch)
                a.zero_()
                with patch.object(lookup, "_read", side_effect=AssertionError("miss on hot row")):
                    b = lookup(batch)
                    np.testing.assert_array_equal(b.view(torch.uint16).numpy(), rows[batch.numpy()])
                self.assertEqual(lookup.hits, 3)
                mixed = torch.tensor([0, 3, 6, 4, 8, 11, 11])
                for _ in range(2):
                    np.testing.assert_array_equal(lookup(mixed).view(torch.uint16).numpy(), rows[mixed.numpy()])
                changed = np.bitwise_not(rows)
                lookup.bind(parts("new", changed))
                np.testing.assert_array_equal(lookup(mixed).view(torch.uint16).numpy(), changed[mixed.numpy()])
                lookup.reserve(0)
                self.assertEqual(lookup.cache_bytes, 0)
                np.testing.assert_array_equal(lookup(mixed).view(torch.uint16).numpy(), changed[mixed.numpy()])
                with self.assertRaises(IndexError):
                    lookup(torch.tensor([12]))
            finally:
                lookup.maps.clear()
