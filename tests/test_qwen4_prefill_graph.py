# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic expert routes, no checkpoint, prompts or model files."""

from collections import namedtuple
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

from heretic.qwen4_dispatch import dispatcher
from heretic.qwen4_experts import ExpertPool, PagedExperts
from heretic.qwen4_pipeline import BatchPipeline, generate_pair
from heretic.qwen4_schedule import GpuSchedule, ProjectionGraphs


def _fixture(device):
    entry = namedtuple("Entry", "shape length dtype")
    gen = torch.Generator().manual_seed(8)

    def bf(*shape):
        return torch.randn(*shape, generator=gen).bfloat16()

    model = NS(gate_up_proj=bf(12, 32, 64), down_proj=bf(12, 64, 16), act_fn=F.silu)
    entries = {"ex." + k: entry(t.shape, t.nbytes, "BF16")
               for k, t in vars(model).items() if isinstance(t, torch.Tensor)}
    cache = NS(device=torch.device(device), gpu={}, ram={}, safe_mode=False, file_bytes=0,
               config=NS(ram_limit_mib=None, vram_limit_mib=None))
    pool = ExpertPool(cache)
    layer = PagedExperts(model, entries, "ex", pool)
    layer._rank = Mock()
    pool.dispatch = dispatcher()
    for i, key in enumerate(layer.pages):
        page = torch.cat((model.gate_up_proj[i].flatten(), model.down_proj[i].flatten()))
        if i == 2:
            cache.gpu[key] = page.to(device)
        else:
            cache.ram[key] = page

    def inputs(rows, sequence):
        ids = torch.tensor(sequence).roll(1).repeat((rows + 1) // 2, 1)[:rows]
        return bf(rows, 64).to(device), ids.to(device), bf(*ids.shape).to(device)

    lanes = (inputs(39, [[2, 3, 6], [4, 9, 12]]), inputs(3, [[2, 4, 5], [1, 10, 12]]))
    schedule = GpuSchedule.__new__(GpuSchedule)
    schedule.peer = object()
    schedule.disabled = schedule.prefill_disabled = False
    schedule.prefill_checked = set()
    schedule.prefill_pairs = schedule.prefill_reused = 0
    pool.schedule = schedule
    return layer, lanes, schedule


class PrefillTests(TestCase):
    @torch.no_grad()
    def test_stable_union_with_sentinel_and_different_lengths(self):
        layer, lanes, schedule = _fixture("cpu")
        pool = layer.pool
        if pool.dispatch is None:
            self.skipTest("Native dispatcher unavailable")
        expected = tuple(layer(*lane) for lane in lanes)
        requests = []

        def fetch(active, files, stack, protected):
            requests.extend(active)
            self.assertIn(2, protected)
            for i in range(0, len(active), 3):
                yield [pool.cache.gpu.get(layer.pages[k], pool.cache.ram.get(layer.pages[k]))
                       for k in active[i:i+3]]

        pool.pipeline = BatchPipeline(1)

        @torch.no_grad()
        def run(batch):
            pool.pipeline.begin()
            result = schedule.prefill(layer, *batch, torch.zeros_like(batch[0]))
            pool.pipeline.end()
            return result

        with patch.object(layer, "_fetch", side_effect=fetch):
            # The separate first-use reference is checked in the test below.
            schedule.prefill_checked.add(0)
            results = pool.pipeline.run(lambda: run(lanes[0]), lambda: run(lanes[1]))
        self.assertEqual(requests, [1, 2, 3, 4, 5, 6, 9, 10])
        self.assertEqual(schedule.prefill_reused, 2)
        for result, ref in zip(results, expected):
            self.assertTrue(torch.equal(result.view(torch.int16), ref.view(torch.int16)))

    @torch.no_grad()
    def test_reject_mismatching_first_use_and_release_reference_guard(self):
        layer, lanes, schedule = _fixture("cpu")
        expected = tuple(layer(*lane) for lane in lanes)
        batches = tuple((*lane, torch.zeros_like(lane[0])) for lane in lanes)
        layer.pool.dispatch = lambda *args: None
        results = schedule._prefill_pair(layer, *batches)
        self.assertTrue(schedule.prefill_disabled)
        self.assertFalse(layer.pool.checking)
        for result, ref in zip(results, expected):
            self.assertTrue(torch.equal(result.view(torch.int16), ref.view(torch.int16)))

    @torch.no_grad()
    def test_masked_lane_and_first_use_error(self):
        layer, lanes, schedule = _fixture("cpu")
        lane = (lanes[1][0], torch.full_like(lanes[1][1], 12), lanes[1][2])
        batch = (*lane, torch.zeros_like(lane[0]))
        with patch.object(layer, "forward", side_effect=RuntimeError("reference")):
            with self.assertRaisesRegex(RuntimeError, "reference"):
                schedule._prefill_pair(layer, batch, batch)
        self.assertFalse(layer.pool.checking)
        self.assertEqual(schedule.prefill_checked, set())
        self.assertEqual(layer.pool.transfer_bytes, 0)


@skipUnless(torch.cuda.is_available(), "CUDA required")
class GpuTests(TestCase):
    @torch.inference_mode()
    def test_device_ring_replay_preserves_pages_across_queued_decodes(self):
        from heretic.qwen4_staging import TripleTransfers

        layer, _, _ = _fixture("cuda")
        pool = layer.pool
        if pool.dispatch is None:
            self.skipTest("Native dispatcher unavailable")
        cache = pool.cache
        cache.ram[layer.pages[2]] = cache.gpu.pop(layer.pages[2]).cpu()
        pool.transfers = TripleTransfers(cache.device, layer.size, 12)
        self.addCleanup(pool.transfers.executor.shutdown)
        pool.schedule = GpuSchedule(cache.device, 12, 4, 2, layer)
        if pool.schedule.cold is None:
            self.skipTest("Projection graph unavailable")
        self.assertEqual(len(pool.schedule.cold.direct), 6)
        x = torch.randn((4, 64), dtype=torch.bfloat16, device=cache.device)
        weights = torch.randn((4, 2), dtype=x.dtype, device=x.device)
        ids = torch.arange(8, device=x.device).reshape(4, 2)
        pool.checking = True
        expected = [layer(x, ids + i, weights) for i in range(5)]
        pool.checking = False
        main = torch.cuda.current_stream()
        second = torch.cuda.Stream()
        second.wait_stream(main)
        with torch.cuda.stream(second):
            outputs = [layer(x, ids + i % 5, weights) for i in range(25)]
        main.wait_stream(second)
        self.assertGreater(pool.schedule.cold.direct_pages, 0)
        self.assertTrue(torch.equal(torch.stack(outputs).view(torch.int16),
                                    torch.stack(expected * 5).view(torch.int16)))

    @torch.inference_mode()
    def test_prefill_hook_unequal_shapes_and_reuse(self):
        layer, lanes, schedule = _fixture("cuda")
        pool = layer.pool
        if pool.dispatch is None:
            self.skipTest("Native dispatcher unavailable")
        pool.checking = True
        expected = tuple(layer(*lane) for lane in lanes)
        pool.checking = False
        stream = NS(expert_pool=pool, device=pool.cache.device)

        def run(lane):
            pool.pipeline.begin()
            result = layer(*lane)
            pool.pipeline.end()
            return result

        for _ in range(2):
            pool.reset_stats()
            results = generate_pair(stream, lambda: run(lanes[0]), lambda: run(lanes[1]), rows=1)
            for result, ref in zip(results, expected):
                self.assertTrue(torch.equal(result.view(torch.int16), ref.view(torch.int16)))
        self.assertEqual(pool.transfer_bytes, 7 * layer.page_bytes)
        self.assertEqual(schedule.prefill_checked, {0})
        self.assertEqual(schedule.prefill_pairs, 2)
        self.assertEqual(schedule.prefill_reused, 4)
        self.assertFalse(schedule.prefill_disabled)

    @torch.inference_mode()
    def test_projection_bound_slot_replay_and_fallback(self):
        if dispatcher() is None:
            self.skipTest("Native dispatcher unavailable")
        stream = torch.cuda.Stream()
        project = torch.ops.heretic_qwen4.project_ranges.default
        layer = NS(shapes=(None, (12, 64, 16)), size=3 * 64 * 16)
        graph = ProjectionGraphs(stream, layer, (4, 4), project, width=2)
        main = torch.cuda.current_stream()
        gpu = dict(device=main.device, dtype=torch.bfloat16)
        slots = torch.randn((3, 4, layer.size), **gpu)
        graph.bind_staging(stream, NS(stream=main, device_windows=slots))
        self.assertEqual(len(graph.direct), 6)
        x = torch.randn((4, 64), **gpu)
        weights = torch.randn((4, 4), **gpu)
        positions = torch.arange(16, device=main.device)
        coords = torch.stack([positions // 4, positions % 4])
        ranges = [0, 1, 1, 1, 2, 1, 3, 1]
        for repeat in range(12):
            slot = slots[repeat % 3]
            slot.normal_()
            pages = list(slot.unbind())
            if repeat >= 9:
                pages.reverse()  # Same storage but different layout, use private scratch.
            parts = x.new_zeros((16, 64))
            expected = torch.zeros_like(parts)
            graph.run(parts, x, coords, weights, pages, ranges, 16)
            project(expected, x, coords, weights, pages, ranges, 16)
            self.assertTrue(torch.equal(expected.view(torch.int16), parts.view(torch.int16)))
        self.assertEqual(graph.direct_pages, 24)
        self.assertEqual(len(graph.direct_checked), 6)
