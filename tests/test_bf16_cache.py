# SPDX-License-Identifier: AGPL-3.0-or-later
import os
import threading
import unittest
from unittest.mock import Mock, patch

import torch

from heretic import bf16_cache as cache, bf16_codec as codec
from heretic.layer_cache import LayerWeightCache


class Upload:
    def __init__(self):
        self.packed = 0

    def upload(self, host):
        return host.clone()

    def upload_packed(self, item):
        self.packed += 1
        return item.to("cpu")


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(256, 1024, generator=torch.Generator().manual_seed(177)).bfloat16()
        self.upload = Upload()
        self.load = Mock(return_value=self.x)
        self.env = patch.dict(os.environ, HERETIC_BF16_CACHE="auto", HERETIC_BF16_CACHE_MIB="2")
        self.env.start()
        self.addCleanup(self.env.stop)
        budget = patch.object(cache, "_budget", return_value=(2**30, 2**30))
        self.budget = budget.start()
        self.addCleanup(budget.stop)

    def read(self, key, device="cuda:0"):
        return cache.read_weight(key, self.load, device, upload=self.upload.upload, nbytes=self.x.nbytes)

    def admit(self, key):
        self.assertIsNone(self.read(key))
        raw = self.read(key)
        self.assertTrue(torch.equal(raw.view(torch.int16), self.x.view(torch.int16)))
        # Wait for this specific encode, not for a later job on another worker.
        import time
        deadline = time.monotonic()+10
        while key in cache._ACTIVE.pending and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertIn(key, cache._ACTIVE.pages)

    def test_repeated_reads_eviction_and_session_scope(self):
        if not codec.enabled() or not codec._native():
            self.skipTest("requires host codec")
        self.assertIsNone(self.read("x"))
        with cache.cache_session():
            self.assertIsNone(self.read("x", "cpu"))
            self.admit("x")
            self.admit("y")
            self.assertTrue(torch.equal(self.read("x").view(torch.int16), self.x.view(torch.int16)))
            self.assertEqual(self.upload.packed, 1)
            self.assertEqual(self.load.call_count, 2)
            self.assertEqual(cache.prioritize(1024, Mock(side_effect=[0, 2048])), 2048)
            self.assertEqual(set(cache._ACTIVE.pages), {"x"})
            self.assertIsNone(self.read("y"))
            cache.release()
            self.assertIsNone(self.read("x"))
            self.assertEqual(cache._ACTIVE.used, 0)
        self.assertIsNone(cache._ACTIVE)
        with cache.cache_session():
            self.assertIsNone(self.read("x"))

    def test_no_duplicate_encode_while_pending(self):
        if not codec.enabled() or not codec._native():
            self.skipTest("requires host codec")
        start = threading.Event()
        done = threading.Event()
        encode = codec.pack_host

        def wait(value):
            start.set()
            done.wait(3)
            return encode(value)

        with cache.cache_session(), patch.object(codec, "pack_host", side_effect=wait):
            self.read("x")
            self.read("x")
            try:
                self.assertTrue(start.wait(3))
                self.assertIsNone(self.read("x"))
                self.assertEqual(self.load.call_count, 1)
                cache.release()
            finally:
                done.set()

    def test_pressure_and_opt_out(self):
        self.budget.return_value = (2**30, self.x.nbytes)
        with cache.cache_session():
            for _ in range(3):
                self.assertIsNone(self.read("x"))
        self.load.assert_not_called()
        with patch.dict(os.environ, HERETIC_BF16_CACHE="off"), cache.cache_session():
            self.assertFalse(cache.enabled())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_quant_teacher_cache_and_prefetch_on_cuda(self):
        from pathlib import Path
        from types import SimpleNamespace
        from heretic.layer_stream import Entry
        from heretic.quant_bf16 import cached_matrix
        from heretic.quant_pipeline import Transfers

        if not codec.enabled() or not codec._native():
            self.skipTest("requires host codec")
        key = "model.language_model.layers.3.self_attn.q_proj.weight"
        entry = Entry(Path(__file__), 0, self.x.nbytes, tuple(self.x.shape), "BF16")
        store = SimpleNamespace(signature="synthetic", entries={key: entry})
        device = torch.device("cuda:0")
        mapped = Mock(return_value=self.x)

        def load(i, upload):
            return cached_matrix(store, key, device, upload=upload, mapped=mapped)

        with cache.cache_session(), Transfers(device, 1) as pipe:
            self.assertIsNone(load(0, None))
            for _, raw in pipe.layers([0], load):
                self.assertTrue(torch.equal(raw.cpu().view(torch.int16), self.x.view(torch.int16)))
            cache._ACTIVE.pool.shutdown(wait=True)
            for _, value in pipe.layers(range(4), load):
                self.assertTrue(torch.equal(value.cpu().view(torch.int16), self.x.view(torch.int16)))
            mapped.assert_called_once_with(key)
            self.assertEqual(cache._ACTIVE.hits, 4)

    def test_dense_cache_and_raw_vram_budget(self):
        if not codec.enabled() or not codec._native():
            self.skipTest("requires host codec")
        layer = object.__new__(LayerWeightCache)
        layer.device = torch.device("cuda:0")
        layer.gpu, layer.ram = {}, {}
        layer.safe_mode = False
        layer.buffer = None
        entry = Mock(dtype="BF16", shape=self.x.shape)
        entry.load.return_value = self.x
        key = entry, torch.bfloat16
        layer.uses = {key: 1}
        layer._fill(layer.ram, torch.device("cpu"), lambda: 2**30, None)
        item = layer.ram[key]
        self.assertIsInstance(item, codec.Packed)
        layer.device = torch.device("cpu")
        self.assertTrue(torch.equal(layer.get(*key).view(torch.int16), self.x.view(torch.int16)))
        layer.spare_vram = Mock(return_value=item.nbytes)
        layer._relieve_host(1, 0)
        self.assertFalse(layer.gpu)
        layer.ram[key] = item
        layer.spare_vram.return_value = item.raw_nbytes
        layer._relieve_host(1, 0)
        self.assertTrue(torch.equal(layer.gpu[key].view(torch.int16), self.x.view(torch.int16)))
