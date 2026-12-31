# SPDX-License-Identifier: AGPL-3.0-or-later
"""Only synthetic BF16 rows, prompts represented by small integer tensors."""

import gc
import unittest
from collections import namedtuple
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from heretic.qwen4_adapters import trial_adapters
from heretic.qwen4_experts import ExpertPool, PagedExperts


def small_pool(device="cpu"):
    up = torch.arange(4 * 4 * 8, dtype=torch.bfloat16).reshape(4, 4, 8) / 128
    down = torch.arange(4 * 8 * 2, dtype=torch.bfloat16).reshape(4, 8, 2) / 64
    size = (up.nbytes + down.nbytes) // 4
    cache = NS(gpu={}, ram={}, device=torch.device("cpu"), safe_mode=False,
               config=NS(vram_limit_mib=None, ram_limit_mib=None),
               vram_room=lambda: 4 * size, ram_room=lambda: 1024**3, block_reserve=0)
    pool = ExpertPool(cache)
    entry = namedtuple("Entry", "idx shape length dtype")
    layers = []
    for i in range(2):
        store = {"moe." + key: entry(i, t.shape, t.nbytes, "BF16")
                 for key, t in (("gate_up_proj", up), ("down_proj", down))}
        layers.append(PagedExperts(NS(gate_up_proj=up, down_proj=down,
                                      act_fn=torch.nn.functional.silu), store, "moe", pool))
    pool.configure(layers)
    cache.device = torch.device(device)
    cache.vram_room = lambda: 0
    for layer in layers:
        for i, key in enumerate(layer.pages):
            data = torch.cat([up[i].flatten(), down[i].flatten()])
            if i < 2:
                cache.gpu[key] = data.to(device)
            else:
                cache.ram[key] = data
    return pool, layers


class BalanceTests(unittest.TestCase):
    @torch.no_grad()
    def check_exchange(self, device):
        pool, (a, b) = small_pool(device)
        b.resident_mask()
        x = torch.ones((2, 8), dtype=torch.bfloat16, device=device)
        ids = torch.tensor([[2, 1], [0, 2]], device=device)
        scales = torch.tensor([[0.25, 0.75], [0.5, 0.5]], device=device).bfloat16()
        expected = a(x, ids, scales)
        for _ in range(pool.BALANCE_INTERVAL):
            pool.begin_pass(1)
            self.assertTrue(torch.equal(expected.view(torch.int16), a(x, ids, scales).view(torch.int16)))
        self.assertEqual(pool._exchanges, 1)
        self.assertEqual(pool._limits, [3, 1])
        self.assertEqual(len(pool.cache.gpu), pool.quota)
        self.assertIn(a.pages[2], pool.cache.gpu)
        self.assertEqual(int(b.resident_mask().sum()), 1)
        self.assertFalse(pool.cache.gpu.keys() & pool.cache.ram.keys())
        pool.reset_stats()
        self.assertTrue(torch.equal(expected, a(x, ids, scales)))
        self.assertEqual(pool.transfer_bytes, 0)

    def test_saturated(self):
        self.check_exchange("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_saturated(self):
        self.check_exchange("cuda:0")

    def test_stale_and_safe(self):
        pool, (a, b) = small_pool()
        pool._heat[0, 2] = 5
        pool._balance()
        self.assertTrue(pool.has_loan(0, [2]))
        _, donor = pool._loans[0][2]
        pool.cache.gpu.pop(donor)
        self.assertIsNone(pool.claim_loan(0, 2, a.page_bytes))
        pool.cache.safe_mode = True
        pool._balance()
        self.assertFalse(pool._loans)
        self.assertEqual(pool._exchanges, 0)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TrialTests(unittest.TestCase):
    def test_streamed_lora_and_prefix(self):
        if find_spec("transformers.models.qwen4_moe") is None:
            self.skipTest("requires the Qwen4 BF16 dependency overlay")
        from qwen4_bf16_smoke import (AutoModelForImageTextToText, BatchEncoding, LayerStream,
                                     LayerWeightCacheSettings, Model, layerwise_logits, make_reference)

        torch.manual_seed(27)
        with TemporaryDirectory(prefix="trial-qwen4-reuse-") as td:
            path = Path(td) / "tiny"
            make_reference(path)
            settings = NS(seed=27, model=str(path), batch_size=2, study_checkpoint_dir=path,
                          offload_outputs_to_cpu=True, layer_weight_cache=LayerWeightCacheSettings(
                              ram_limit_mib=32, vram_limit_mib=32))
            model = Model.__new__(Model)
            model.settings = settings
            model.qwen4_stream = True
            stream = model.layer_stream = LayerStream(AutoModelForImageTextToText, settings)
            model.model, model.dtype = stream.net, stream.dtype
            model.apply_lora(4)
            ids = torch.tensor([[2, 11, 7, 4, 3, 6], [0, 2, 61, 52, 24, 13], [2, 8, 8, 7, 4, 21]])

            def encode(rows):
                tokens = ids[list(rows)]
                return BatchEncoding({"input_ids": tokens, "attention_mask": tokens.ne(0).long()})

            model.encode_prompts = encode
            rows = [0, 1, 2]
            args = dict(encode([0, 1]).to("cuda:0"), do_sample=False, max_new_tokens=4,
                        pad_token_id=0, output_logits=True, return_dict_in_generate=True)
            try:
                last = stream.layers[-1]
                with torch.no_grad():
                    for adapter in last.adapters:
                        adapter.weight.normal_(0, 0.12)
                originals = [a.weight for a in last.adapters]
                expected = model.model.generate(**args)
                with patch("heretic.qwen4_prefix.KLPrefix.begin", return_value=None):
                    logits = layerwise_logits(model, rows)
                with trial_adapters(stream), torch.no_grad():
                    self.assertTrue(all(g.trial_factors.resident for g in stream.layers))
                    for group in stream.layers:
                        with group.active():
                            for a, p in zip(group.adapters, group.trial_factors.sources, strict=True):
                                self.assertTrue(torch.equal(a.weight.cpu().view(torch.int32),
                                                            p.view(torch.int32)))
                    result = model.model.generate(**args)
                    self.assertTrue(torch.equal(result.sequences, expected.sequences))
                    for a, b in zip(result.logits, expected.logits, strict=True):
                        self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
                    fresh = layerwise_logits(model, rows)
                    self.assertTrue(torch.equal(logits.view(torch.uint8), fresh.view(torch.uint8)))
                    self.assertIsNotNone(stream._kl_prefix)
                    self.assertEqual(stream._kl_prefix.depth, 3)
                self.assertTrue(all(g.trial_factors is None for g in stream.layers))
                with torch.no_grad():
                    originals[0].add_(0.5)
                with trial_adapters(stream), patch.object(stream.embedding, "active",
                                                         side_effect=AssertionError("miss")):
                    reused = layerwise_logits(model, rows)
                with patch("heretic.qwen4_prefix.KLPrefix.begin", return_value=None):
                    direct = layerwise_logits(model, rows)
                self.assertTrue(torch.equal(reused.view(torch.uint8), direct.view(torch.uint8)))
                self.assertFalse(torch.equal(logits, direct))
                # Exhausted VRAM uses a pinned slab and retains all source bits.
                with patch.object(stream.expert_pool, "room", side_effect=lambda gpu: 0 if gpu else 2**20):
                    with trial_adapters(stream), torch.no_grad():
                        self.assertTrue(last.trial_factors.flat.is_pinned())
                        with last.active():
                            self.assertTrue(torch.equal(last.adapters[0].weight.cpu(), originals[0]))
                        originals[0].add_(1)
                        self.assertIsNone(last.trial_factors.get(last))
                        stream.cache.release_trial_buffers()
                        self.assertIsNone(last.trial_factors)
                        self.assertIsNone(stream._kl_prefix)
                with self.assertRaises(KeyboardInterrupt), trial_adapters(stream):
                    raise KeyboardInterrupt()
                self.assertTrue(all(g.trial_factors is None for g in stream.layers))
                self.assertTrue(all(a.weight is p for a, p in zip(last.adapters, originals, strict=True)))
            finally:
                for lookup in stream.paged_lookups:
                    lookup.maps.clear()
                gc.collect()
