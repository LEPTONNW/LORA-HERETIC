# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic VRAM budgets and CPU BF16 routing. No GPU, checkpoint or prompts."""

import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

import torch

from heretic.qwen4_experts import MIB, ExpertPool, ExpertRow, PagedExperts
from heretic.config import LayerWeightCacheSettings
from heretic.layer_cache import GIB, LayerWeightCache, _room


PAGE = 6 * MIB
RESERVE = 256 * MIB


def make_pool(layers=40, count=256, page=PAGE, initial=0):
    cache = NS(
        device=torch.device("cpu"), block_reserve=RESERVE, safe_mode=False,
        config=NS(vram_limit_mib=None, ram_limit_mib=None, vram_target_percent=96),
        gpu={}, ram={}, free=initial, ram_room=lambda: 16 * 1024 * MIB,
    )
    cache.vram_room = lambda: RESERVE + cache.free
    pool = ExpertPool(cache)
    pool.configure([NS(num_experts=count, size=page // 2, page_bytes=page) for _ in range(layers)])
    return pool


def sample(pool, passes=ExpertPool.GROW_INTERVAL):
    for i in range(passes):
        pool.begin_pass(i + 1)


def fill(pool, pages):
    for i in range(pages):
        pool.cache.gpu[ExpertRow("up", "down", i), torch.bfloat16] = NS(nbytes=PAGE)


class OOMStepTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("heretic.layer_cache.empty_cache"))
        self.enterContext(patch("heretic.layer_cache.print"))
        self.send = self.enterContext(patch("heretic.layer_cache.send"))
        self.enterContext(patch("heretic.layer_cache._host_memory", return_value=NS(
            ullTotalPhys=64*GIB, ullAvailPhys=20*GIB, ullAvailPageFile=20*GIB)))
        self.enterContext(patch.object(torch.cuda, "mem_get_info", return_value=(8*GIB, 24*GIB)))

    def cache(self, target=97.5, qwen4=True):
        policy = LayerWeightCacheSettings(vram_target_percent=target, qwen4_vram_target_percent=97.5)
        return LayerWeightCache(torch.device("cuda:0"), bytearray(), policy, qwen4=qwen4)

    def test_qwen4_lowers_each_time_and_then_evicts(self):
        cache = self.cache()
        for target in [95, 90, 85]:
            self.assertTrue(cache.recover("BF16"))
            self.assertEqual(cache.config.vram_target_percent, target)
            self.assertEqual(cache.config.ram_target_percent, 85)
            self.assertEqual(cache.safe_mode, target == 85)
        cache.gpu["temp"] = NS(nbytes=GIB)
        self.assertTrue(cache.recover("BF16"))
        self.assertFalse(cache.gpu)
        self.assertFalse(cache.recover("BF16"))
        self.assertEqual(self.send.call_args_list, [
            call("safe", gpu=p, ram=85) for p in (95, 90, 85)
        ])
        self.assertEqual(self.cache().config.vram_target_percent, 97.5)

    def test_lower_start_never_increases_and_gemma_keeps_original_fallback(self):
        cache = self.cache(93)
        cache.recover("BF16")
        self.assertEqual(cache.config.vram_target_percent, 90)
        cache = self.cache(80)
        cache.recover("BF16")
        self.assertEqual(cache.config.vram_target_percent, 80)
        cache = self.cache(90, qwen4=False)
        cache.recover("BF16")
        self.assertTrue(cache.safe_mode)
        self.assertEqual(cache.config.vram_target_percent, 85)

    def test_repeated_oom_retries_same_refit_and_propagates_other_errors(self):
        from heretic.modifiers.staged_ara import StagedARA

        cache = self.cache()
        ctx = NS(get_model=lambda: NS(layer_stream=NS(cache=cache, trial_engine=None)))
        plan = NS(layers=[dict(slot=-1, mode="test", parameters={})])
        fit = Mock(side_effect=[torch.cuda.OutOfMemoryError("test") for _ in range(3)] + [None])
        modifier = NS(_fit_one=fit, bank_id="test", directory=Path("absent-test-folder"))
        with patch("heretic.modifiers.staged_ara.empty_cache"):
            StagedARA._refit(modifier, ctx, plan)
            self.assertEqual(fit.call_count, 4)
            self.assertEqual(cache.config.vram_target_percent, 85)
            fit.side_effect = RuntimeError("different error")
            with self.assertRaisesRegex(RuntimeError, "different error"):
                StagedARA._refit(modifier, ctx, plan)
            self.assertEqual(fit.call_count, 5)


class ExpertCacheTests(unittest.TestCase):
    def test_board_limit_uses_real_usage_and_counts_allocator_growth(self):
        pool = make_pool()
        pool.cache.config.vram_target_percent = 97.5
        pool.cache.free = -900 * MIB
        total = 24463 * MIB
        used = 22597 * MIB
        pool._sensor = NS(read_vram=lambda: (used, total))
        pool._overhead = 693 * MIB
        # No change to first prefill or the longer-lived KL workspace.
        self.assertEqual(pool.room(True), 0)
        self.assertIsInstance(_room(total, total - used, 97.5), int)
        with patch.object(torch.cuda, "memory_reserved", return_value=21904 * MIB):
            pool.begin_pass(1)
            self.assertEqual(pool.room(True), pool.GROW_STEP)
            self.assertEqual(pool.room(True, temporary=True), 0)
            used = 23845 * MIB
            self.assertEqual(f"{used / 2**30:.1f}", "23.3")
            self.assertEqual(pool.room(True), 0)
            used = 22597 * MIB
        with patch.object(torch.cuda, "memory_reserved", return_value=23152 * MIB):
            self.assertEqual(pool.room(True), 0)  # Stale board sample.
        pool._sensor = NS(read_vram=lambda: None)
        self.assertEqual(pool.room(True), 0)
        pool.cache.safe_mode = True
        pool._sensor = NS(read_vram=lambda: (used, total))
        self.assertEqual(pool.room(True), 0)

    def test_prefill_charges_only_unreserved_recurrent_state(self):
        pool = make_pool(initial=0)
        fill(pool, 200)
        used = 16 * 1024 * MIB
        requested = 960 * MIB
        with (patch.object(torch.cuda, "memory_allocated", return_value=used),
              patch.object(torch.cuda, "memory_reserved", return_value=used + requested),
              patch.object(torch.cuda, "empty_cache")):
            pool.begin_pass(1, state_bytes=requested)
            self.assertEqual(pool._resident_pages(), 200)
        with (patch.object(torch.cuda, "memory_allocated", return_value=used),
              patch.object(torch.cuda, "memory_reserved", return_value=used),
              patch.object(torch.cuda, "empty_cache")):
            pool.begin_pass(2, state_bytes=requested)
            self.assertEqual(pool._resident_pages(), 200 - requested // PAGE)
            pool.begin_pass(3)
            self.assertEqual(pool.prefill_floor, 0)
            self.assertEqual(pool._budget(), (RESERVE, RESERVE))

    def test_board_pressure_evicts_only_disposable_pages(self):
        pool = make_pool(initial=80 * PAGE)
        fill(pool, 80)
        dense = ("dense", torch.bfloat16)
        pool.cache.gpu[dense] = NS(nbytes=PAGE)
        pool.cache.config.vram_target_percent = 97.5
        pool._sensor = NS(read_vram=lambda: (23980 * MIB, 24463 * MIB))
        with (patch.object(torch.cuda, "memory_reserved", return_value=0),
              patch.object(torch.cuda, "memory_allocated", return_value=0),
              patch.object(torch.cuda, "empty_cache")):
            pool.begin_pass(2)
        self.assertIn(dense, pool.cache.gpu)
        self.assertLess(pool.quota, 80)
        self.assertEqual(pool._resident_pages(), pool.quota)

    def test_small_board_overrun_does_not_discard_an_extra_layer(self):
        pool = make_pool(layers=2, count=16, initial=24 * PAGE)
        pool._groups = [[(ExpertRow(i, i, j), torch.bfloat16) for j in range(16)] for i in range(2)]
        for group in pool._groups:
            for key in group[:12]:
                pool.cache.gpu[key] = NS(nbytes=PAGE)
        with (patch.object(pool, "_budget", return_value=(-MIB, 24 * MIB)),
              patch.object(torch.cuda, "memory_reserved", return_value=0),
              patch.object(torch.cuda, "memory_allocated", return_value=0),
              patch.object(torch.cuda, "empty_cache")):
            pool.begin_pass(3)
        self.assertEqual(pool.quota, 19)  # 1 MiB over + 24 MiB guard, rounded to 6 MiB rows.
        self.assertEqual((pool.slots_for(0), pool.slots_for(1)), (12, 7))
        self.assertEqual(pool.residency_epoch, 1)

    def test_trial4_underfilled_quota_lends_idle_slots_to_busy_layers(self):
        # The live run stayed at 2,463/2,750. Adding 111 physically affordable
        # pages still falls short of the old ceiling, so uniform growth stalled.
        pool = make_pool(initial=2750 * PAGE)
        pool._groups = [[(ExpertRow(i, i, j), torch.bfloat16) for j in range(256)]
                        for i in range(40)]
        resident = [pool.slots_for(i) for i in range(35)] + [53, 0, 0, 0, 0]
        self.assertEqual(sum(resident), 2463)
        for group, count in zip(pool._groups, resident):
            for key in group[:count]:
                pool.cache.gpu[key] = NS(nbytes=PAGE)
        for step, allowed in enumerate((42, 84, 111)):
            pool.cache.free = (2574 - len(pool.cache.gpu)) * PAGE
            sample(pool, 7)
            for idx in range(150, 250):
                pool._misses[1, idx] = 1
            for idx in range(70, 181):
                pool._misses[0, idx] = 5
            pool._misses[2, 0] = 8  # Now resident. Never count the same page twice.
            pool.begin_pass((step + 1) * 8)
            self.assertEqual(pool.quota, 2463 + allowed)
            self.assertEqual(pool.slots_for(0), resident[0] + allowed)
            self.assertEqual(pool.slots_for(1), resident[1])
            self.assertEqual(pool.slots_for(39), 0)
            self.assertEqual(sum(map(pool.slots_for, range(40))), pool.quota)
            for idx in pool._priority[0]:
                pool.cache.gpu[pool._groups[0][idx]] = NS(nbytes=PAGE)
        self.assertEqual(pool._resident_pages(), 2574)
        pool.cache.free = 0
        sample(pool)
        self.assertEqual(pool.quota, 2574)
        self.assertIn("CUDA room after reserve 0 MiB", pool.report())

    def test_reassigned_slot_overrides_stale_ranking_and_preserves_output(self):
        up = torch.arange(4 * 4 * 8, dtype=torch.bfloat16).reshape(4, 4, 8) / 128
        down = torch.arange(4 * 8 * 2, dtype=torch.bfloat16).reshape(4, 8, 2) / 64
        page = (up.nbytes + down.nbytes) // 4
        pool = make_pool(layers=2, count=4, page=page, initial=4 * page)
        Entry = namedtuple("Entry", "layer shape length dtype")
        original = NS(gate_up_proj=up, down_proj=down, act_fn=torch.nn.functional.silu)
        layers = []
        for i in range(2):
            entries = {"moe." + key: Entry(i, t.shape, t.nbytes, "BF16")
                       for key, t in (("gate_up_proj", up), ("down_proj", down))}
            layers.append(PagedExperts(original, entries, "moe", pool))
        pool.configure(layers)
        layer = layers[0]
        layer.frequency[:] = [100, 90, 80, 0]
        for i, key in enumerate(layer.pages):
            pool.cache.ram[key] = torch.cat([up[i].flatten(), down[i].flatten()])
        x = torch.ones((1, 8), dtype=torch.bfloat16)
        ids = torch.tensor([[0, 1, 3]])
        scales = torch.tensor([[0.5, 0.25, 0.25]], dtype=torch.bfloat16)
        expected = layer(x, ids, scales)
        self.assertEqual(len(pool.cache.gpu), 2)
        pool.cache.free = page
        for step in range(8):
            pool.begin_pass(step)
            self.assertTrue(torch.equal(layer(x, ids, scales), expected))
        self.assertEqual((pool.slots_for(0), pool.slots_for(1)), (3, 0))
        self.assertIn(layer.pages[3], pool.cache.gpu)
        self.assertNotIn(layer.pages[2], pool.cache.gpu)
        pool.reset_stats()
        self.assertTrue(torch.equal(layer(x, ids, scales), expected))
        self.assertEqual((pool.on_gpu, pool.on_host), (3, 0))

    def test_approach_96_percent_in_steps_without_using_scratch(self):
        # Same usable memory and starting occupancy as the 5090 Laptop.
        target = int(23.86 * 1024 * MIB * 0.96)
        initial_used = 22 * 1024 * MIB
        pool = make_pool(initial=2400 * PAGE)
        fill(pool, 2400)
        for added in (42, 84, 111, 111):
            pool.cache.free = target - initial_used - RESERVE - (len(pool.cache.gpu) - 2400) * PAGE
            sample(pool)
            self.assertEqual(pool.quota, 2400 + added)
            fill(pool, pool.quota)
        remaining = target - initial_used - 111 * PAGE
        self.assertTrue(RESERVE <= remaining < RESERVE + PAGE)

    def test_low_water_mark_and_partial_layer_budget(self):
        pool = make_pool(initial=40 * PAGE)
        fill(pool, 40)
        pool.cache.free = 3 * PAGE + PAGE // 2
        sample(pool, 1)
        pool.cache.free = 200 * PAGE
        sample(pool, 6)
        self.assertEqual(pool.quota, 40)
        sample(pool, 1)
        self.assertEqual(pool.quota, 43)
        self.assertEqual([pool.slots_for(i) for i in range(40)], [2] * 3 + [1] * 37)
        pool.cache.free = 3 * PAGE
        sample(pool)
        self.assertEqual(pool.quota, 43)  # Pending pages cannot spend the same budget twice.
        self.assertIn("40/43 pages", pool.report())

    def test_growth_step_explicit_limit_and_full_cache(self):
        pool = make_pool()
        pool.cache.free = 2048 * MIB
        sample(pool)
        self.assertEqual(pool.quota, 42)  # 252 MiB at 6 MiB/page.
        fill(pool, 42)
        pool.cache.gpu["dense", torch.bfloat16] = NS(nbytes=10 * MIB)
        pool.cache.config.vram_limit_mib = 10 + 44 * 6
        sample(pool)
        self.assertEqual(pool.quota, 44)
        pool = make_pool(count=1)
        pool.cache.free = 2048 * MIB
        sample(pool)
        self.assertEqual(pool.quota, 40)
        pool = make_pool()
        pool.cache.config.vram_limit_mib = 0
        pool.cache.free = 2048 * MIB
        sample(pool)
        self.assertEqual(pool.quota, 0)

    def test_pressure_releases_only_experts_and_requires_fresh_samples(self):
        pool = make_pool(initial=80 * PAGE)
        fill(pool, 80)
        dense = ("dense", torch.bfloat16)
        pool.cache.gpu[dense] = NS(nbytes=PAGE)
        pool.cache.free = 16 * PAGE
        sample(pool, 7)
        pool.cache.free = -RESERVE - 2 * MIB
        with (patch.object(torch.cuda, "memory_reserved", return_value=0),
              patch.object(torch.cuda, "memory_allocated", return_value=0),
              patch.object(torch.cuda, "empty_cache")):
            pool.begin_pass(8)
        self.assertEqual(pool.quota, 37)
        self.assertIn(dense, pool.cache.gpu)
        self.assertEqual(len(pool.cache.gpu), 38)
        pool.cache.free = 7 * PAGE
        sample(pool, 7)
        self.assertEqual(pool.quota, 37)
        sample(pool, 1)
        self.assertEqual(pool.quota, 44)
        pool.cache.safe_mode = True
        pool.cache.free = 100 * PAGE
        sample(pool, 16)
        self.assertEqual(pool.quota, 44)

    def test_promote_on_demand_without_changing_bf16_output(self):
        up = torch.arange(4 * 4 * 8, dtype=torch.bfloat16).reshape(4, 4, 8) / 128
        down = torch.arange(4 * 8 * 2, dtype=torch.bfloat16).reshape(4, 8, 2) / 64
        page = (up.nbytes + down.nbytes) // 4
        pool = make_pool(layers=1, count=4, page=page)
        original = NS(gate_up_proj=up, down_proj=down, act_fn=torch.nn.functional.silu)
        Entry = namedtuple("Entry", "shape length dtype")
        entries = {"moe." + key: Entry(t.shape, t.nbytes, "BF16")
                   for key, t in (("gate_up_proj", up), ("down_proj", down))}
        layer = PagedExperts(original, entries, "moe", pool)
        for i, key in enumerate(layer.pages):
            pool.cache.ram[key] = torch.cat([up[i].flatten(), down[i].flatten()])
        x = torch.arange(16, dtype=torch.bfloat16).view(2, 8) / 16
        ids = torch.tensor([[2, 0], [1, 2]])
        scores = torch.tensor([[0.25, 0.75], [0.5, 0.5]], dtype=torch.bfloat16)
        expected = layer(x, ids, scores)
        self.assertEqual(pool.on_host, 3)
        pool.cache.free = 2 * page
        sample(pool)
        self.assertEqual(pool.quota, 2)
        self.assertFalse(pool.cache.gpu)
        # Pressure after the quota change must still prevent new admissions.
        pool.cache.free = 0
        self.assertTrue(torch.equal(layer(x, ids, scores), expected))
        self.assertFalse(pool.cache.gpu)
        pool.cache.free = 2 * page
        self.assertTrue(torch.equal(layer(x, ids, scores), expected))
        self.assertEqual(len(pool.cache.gpu), 2)
        self.assertFalse(pool.cache.gpu.keys() & pool.cache.ram.keys())
        pool.reset_stats()
        self.assertTrue(torch.equal(layer(x, ids, scores), expected))
        self.assertEqual((pool.on_gpu, pool.on_host), (2, 1))
