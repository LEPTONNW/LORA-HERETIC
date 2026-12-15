# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic GGML blocks and reproducible Gumbel draws. No model files needed."""
import sys
from contextlib import nullcontext
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_block as qb
from heretic import quant_codes as codes
from heretic import quant_gumbel as gs
from heretic import quant_memory as qm
from heretic.quantization import TOOLS

if __package__:
    from .test_quant_block import miniature
else:
    from test_quant_block import miniature


class CodeTests(TestCase):
    def setUp(self):
        root = TOOLS.parent / "llama.cpp-b12977" / "gguf-py"
        if not (root / "gguf").is_dir():
            self.skipTest("The packaged GGUF decoder is required")
        self.enterContext(patch.object(sys, "path", [str(root), *sys.path]))
        import gguf
        self.gguf = gguf
        self.cpu = torch.device("cpu")
        self.rng = np.random.default_rng(883)

        def decode(p):
            raw = p.data.reshape(-1, p.data.shape[-1])
            return torch.from_numpy(gguf.dequantize(raw, p.kind).reshape(p.shape).copy())
        self.enterContext(patch.object(qb.Packed, "decode", decode))

    def packed(self, fmt, shape=(2, 768)):
        kind = self.gguf.GGMLQuantizationType[fmt]
        width, size = self.gguf.GGML_QUANT_SIZES[kind]
        data = self.rng.integers(0, 256, (shape[0], shape[1]//width, size), dtype=np.uint8)
        if fmt == "IQ1_M":
            words = data[...,48:].view("<u2")
            bits = np.array(.0003,dtype="<f2").view("<u2")
            words[:] = (words & 0xfff) | ((bits << np.array([12,8,4,0],dtype=np.uint16)) & 0xf000)
        for offset in qb.SCALES[fmt]:
            j = offset % size
            data[..., j:j+2].view("<f2")[:] = .0003
        return qb.Packed(data, kind, shape, width)

    def test_every_neighborhood_roundtrips_exactly_with_gguf(self):
        self.assertEqual(set(codes.SPECS), set(qb.SCALES))
        for fmt, (count, width) in codes.SPECS.items():
            with self.subTest(fmt=fmt):
                packed = self.packed(fmt)
                original = packed.data.copy()
                raw = original.reshape(-1, original.shape[-1])
                ids = codes.read_ids(raw, fmt)
                near = codes.neighbors(fmt)
                self.assertEqual(near.shape[1], count)
                np.testing.assert_array_equal(near[:, 0], np.arange(len(near)))
                self.assertTrue(np.all(np.diff(np.sort(near), axis=1) > 0))
                expanded = codes.expand(packed, self.cpu)
                gain = torch.ones(original.shape[:2])
                self.assertEqual(expanded.shape, (ids.size, count, width))
                for slot in range(count):
                    pick = torch.full((ids.size,), slot, dtype=torch.uint8)
                    alt = codes.repack(packed, pick, gain)
                    buf = alt.data.reshape(raw.shape)
                    np.testing.assert_array_equal(codes.read_ids(buf, fmt), near[ids, slot])
                    torch.testing.assert_close(alt.decode().bfloat16(),
                                               expanded[:, slot].reshape(packed.shape), rtol=0, atol=0)
                    # Invert just the indices. Every other bit must still match.
                    codes.write_ids(buf, fmt, ids)
                    np.testing.assert_array_equal(buf, raw)
                np.testing.assert_array_equal(original, packed.data)

    def test_original_distance_breaks_ties_and_retains_incumbent(self):
        p = self.packed("Q5_0")
        search = gs.CodeSearch({"q": p}, self.cpu, gs.Transfers(self.cpu, False))
        candidate = search.options["q"][:, 2].reshape(p.shape)
        search.initialize({"q": candidate})
        scores = search.logits["q"]
        self.assertTrue((scores[:, 0] > scores[:, 2]).all())
        self.assertTrue((scores[:, 2] > scores[:, 1]).all())
        self.assertTrue((scores[:, 2] == 0).all())

    def test_cache_pressure_streams_before_oom_and_retries_with_smaller_shards(self):
        budget = qm.Budget(1000, 100, 50, 1000)
        called, attempts = [], []

        def run(device, parts, *, gpu_bytes=None):
            called.append((parts, gpu_bytes))
            if len(called) == 1:
                raise torch.cuda.OutOfMemoryError()
            return True

        with (patch.object(qm, "_snapshot", return_value=budget),
              patch.object(qm, "_measure", return_value=nullcontext()),
              patch.object(torch.cuda, "empty_cache")):
            self.assertTrue(qm.run_bounded(run, (100, 500, 8), torch.device("cuda:0"),
                                           attempts, cache_bytes=500))
        self.assertEqual(called, [(1, 150), (2, 350)])
        self.assertEqual([a["limit_pct"] for a in attempts], [90, 85])
        self.assertTrue(all(a["streaming"] for a in attempts))

    def test_microbatches_draw_independently_and_replay_exact_gradients(self):
        for fmt in ["IQ2_S", "IQ3_S", "Q5_0"]:
            packed = {"q": self.packed(fmt)}
            search = gs.CodeSearch(packed, self.cpu, gs.Transfers(self.cpu, False))
            table = search.options["q"]
            param = search.logits["q"].clone().requires_grad_(True)
            w = torch.empty(packed["q"].shape, requires_grad=True)
            draws = []
            for i in range(4):
                seed = 1234 + i
                search.draw({"q": w}, .7, seed)
                draws.append(w.detach().clone())
                (w.square().mean()/4).backward()
                search.backward({"q": w}, .7, seed)
                self.assertIsNone(w.grad)
                prob = gs.probabilities(param, .7, torch.Generator().manual_seed(seed))
                ref = torch.bmm(prob.bfloat16()[:, None], table).float()
                torch.testing.assert_close(ref.reshape_as(w), w)
                (ref.square().mean()/4).backward()
            self.assertTrue(all(not torch.equal(draws[0], other) for other in draws[1:]))
            torch.testing.assert_close(search.grad["q"], param.grad, atol=1e-11, rtol=1e-4)
            search.update(.1)
            self.assertEqual(torch.count_nonzero(search.grad["q"]), 0)

    def test_joint_attention_mlp_hard_codes_and_reproducible_retry(self):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer
        torch.manual_seed(143)
        cfg = miniature()
        cfg.hidden_size, cfg.num_attention_heads = 256, 8
        cfg.per_layer_config[0].num_attention_heads = 8
        state = Gemma4TextDecoderLayer(cfg, 0).bfloat16().state_dict()
        packed = {}
        for name, key in qb.NAMES.items():
            p = packed[name] = self.packed("IQ2_S" if name in "qkvo" else "IQ3_S",
                                          tuple(state[key].shape))
            # A known nearby code assignment gives both paths a target to learn.
            table = codes.expand(p, self.cpu)
            state[key] = table[:, 1].reshape(p.shape).contiguous()
        x = torch.randn(67, 8, cfg.hidden_size, dtype=torch.bfloat16)
        pos = torch.arange(8).repeat(67, 1)
        rows = qb.Streams(x, x.clone(), pos, torch.zeros_like(pos), 65)
        snapshots = {k: v.data.copy() for k, v in packed.items()}
        calls = []
        original = gs.CodeSearch.update

        def check(search, lr):
            calls.append({k: float(v.abs().sum()) for k, v in search.grad.items()})
            original(search, lr)
        with patch.object(gs.CodeSearch, "update", check):
            first = qb.fit(cfg, 0, state, packed, rows, self.cpu, 1)
        self.assertEqual(len(calls), 32)
        self.assertTrue(all(all(v > 0 for v in entry.values()) for entry in calls))
        candidate, _, _, meta = first
        self.assertEqual(meta["code_search"]["draws"], 128)
        self.assertEqual(meta["unique_train_tokens"], 65*8)
        self.assertEqual(meta["processed_train_tokens"], 128*8)
        self.assertEqual(first[2].shape, x.shape)
        self.assertLessEqual(meta["after_nmse"], meta["before_nmse"])
        self.assertIsNotNone(candidate)
        self.assertLess(meta["after_nmse"], meta["before_nmse"])
        self.assertTrue(all(v > 0 for v in meta["code_search"]["changed_by_projection"].values()))
        self.assertEqual(meta["validation"][0]["changed_codes"], 0)
        repeat = qb.fit(cfg, 0, state, packed, rows, self.cpu, 1)
        self.assertEqual(meta, repeat[3])
        # Recomputing shards for backward must retain a single draw per window.
        split = qb.fit(cfg, 0, state, packed, rows, self.cpu, 2, steps=4)
        self.assertEqual(split[3]["code_search"]["draws"], 16)
        self.assertLessEqual(split[3]["after_nmse"], split[3]["before_nmse"])
        if torch.cuda.is_available():
            gpu_split = qb.fit(cfg, 0, state, packed, rows, torch.device("cuda:0"), 2,
                               steps=4, gpu_bytes=0)
            self.assertEqual(gpu_split[3]["code_search"]["draws"], 16)
            self.assertTrue(gpu_split[3]["code_search"]["streaming"])
            self.assertLessEqual(gpu_split[3]["after_nmse"], gpu_split[3]["before_nmse"])
        for name, p in packed.items():
            np.testing.assert_array_equal(p.data, snapshots[name])
            if candidate:
                np.testing.assert_array_equal(candidate[name].data, repeat[0][name].data)

    @skipUnless(torch.cuda.is_available(), "CUDA streaming check")
    def test_streamed_tiles_match_resident_with_multiple_buffer_swaps(self):
        device = torch.device("cuda:0")
        packed = {"k": self.packed("IQ3_S"), "down": self.packed("Q5_0")}
        results = []
        for budget in (None, 0, 2**30):
            transfers = gs.Transfers(device, budget is not None, tile_bytes=2048)
            try:
                engine = gs.CodeSearch(packed, device, transfers, gpu_bytes=budget)
                engine.initialize({name: p.decode() for name, p in packed.items()})
                weights = {k: torch.empty(v.shape, device=device, requires_grad=True)
                           for k, v in packed.items()}
                for i in range(4):
                    engine.draw(weights, .7, 6754+i)
                    (sum(w.square().mean() for w in weights.values())/4).backward()
                    engine.backward(weights, .7, 6754+i)
                engine.update(.1)
                results.append([x.detach().cpu() for pool in (weights, engine.logits, engine.moments)
                                for x in pool.values()])
            finally:
                transfers.close()
        for result in results[1:]:
            for a, b in zip(results[0], result, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
