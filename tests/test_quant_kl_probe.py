# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic CPU BF16 comparisons. No checkpoint, dataset or native GGUF library."""
import sys
import unittest
from collections import Counter
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_bench as bench, quant_kl_probe as probe, quant_report


class Reader:
    def __init__(self, source, parent):
        self.device = torch.device("cpu")
        self.source = source
        self.parent = parent
        self.store = NS(entries={k: NS(shape=tuple(t.shape)) for k, t in source.items()})
        self.reads = Counter()

    def pair(self, key, layer, *, rows=None, measure=True, student_only=False):
        self.reads[key, student_only] += 1
        teacher, student = self.source[key], self.parent[key]
        if rows is not None:
            start, size = rows
            teacher, student = teacher[start:start+size], student[start:start+size]
        return None if student_only else teacher, student

    def begin(self):
        pass

    def end(self, layer):
        pass


class ProbeTests(unittest.TestCase):
    def setUp(self):
        from transformers.models.gemma4 import modeling_gemma4 as gemma

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.cfg = gemma.Gemma4TextConfig(
            hidden_size=32, head_dim=16, global_head_dim=16, intermediate_size=48,
            num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=3,
            layer_types=["sliding_attention", "sliding_attention", "full_attention"],
            hidden_size_per_layer_input=0, attention_k_eq_v=True, sliding_window=5,
            vocab_size=67, final_logit_softcapping=4.)
        self.cfg._attn_implementation = "sdpa"
        self.docs = [dict(label="ko", ids=[2, 3, 4, 14, 30]),
                     dict(label="code", ids=[2, 8, 9, 13, 4, 5, 6])]
        self.source = {"embed_tokens.weight": torch.randn(67, 32).bfloat16(),
                       "norm.weight": torch.ones(32).bfloat16()}
        layers = []
        for i in range(3):
            block = gemma.Gemma4TextDecoderLayer(self.cfg, i).eval()
            layers.append({k: f"layers.{i}.{k}" for k in block.state_dict()})
            self.source.update({layers[i][k]: v.bfloat16() for k, v in block.state_dict().items()})
        self.parent = {k: (v.float() + .01*torch.randn_like(v.float())).bfloat16()
                       for k, v in self.source.items()}
        self.reader = Reader(self.source, self.parent)
        self.d = NS(pre="", paths=layers.__getitem__, bf=torch.bfloat16,
                    hdr={k: dict(shape=tuple(t.shape)) for k, t in self.source.items()},
                    gguf=NS(GGMLQuantizationType={"ALT": "ALT"}, GGML_QUANT_SIZES={"ALT": (1, 1)}))
        self.enterContext(patch.dict(sys.modules, {"capture_dense31": gemma, "dense31": self.d}))
        self.enterContext(patch.object(probe, "_config", return_value=self.cfg))
        self.enterContext(patch.object(bench.data, "LIMIT", 32))
        self.enterContext(patch.object(bench, "host_room", return_value=4*2**30))
        self.enterContext(patch.object(torch.cuda, "is_available", return_value=False))
        self.enterContext(patch("builtins.print"))
        self.one = layers[1]["mlp.down_proj.weight"]
        self.two = layers[2]["mlp.down_proj.weight"]

    def load(self, key, fmt):
        t = self.parent[key]
        return NS(kind=fmt, shape=tuple(t.shape), width=1, data=np.zeros(t.numel(), np.uint8),
                  decode=lambda: -t.float())

    @torch.inference_mode()
    def expected(self, plan):
        student = dict(self.parent)
        for k, fmt in plan.items():
            student[k] = self.load(k, fmt).decode().bfloat16()
        reader = Reader(self.source, student)
        device = reader.device
        layout = bench.Layout(dict(SELECTION=self.docs, REPORT=[]))
        states = torch.empty(2, len(layout.ids), 32, dtype=self.d.bf)
        head = "embed_tokens.weight"
        bench._embed(reader, states, layout.ids, head, device)
        bench._layer_scores(reader, self.d, self.cfg, states, layout, device, "test", False, guard=True)
        values = bench._head(reader, states, head, self.cfg.final_logit_softcapping, device)
        return quant_report._metrics(values, ~layout.report)

    def test_same_as_independent_scoring_across_forks_and_groups(self):
        plans = {"parent": {}, "one": {self.one:"ALT"}, "copy": {self.one:"ALT"},
                 "both": {self.one:"ALT", self.two:"ALT"}, "two": {self.two:"ALT"}}
        commits = []
        with patch.object(probe, "GROUP_SIZE", 4):
            scores = probe.score_plans(self.reader, NS(), self.docs, plans, self.load,
                                       lambda tag, score: commits.append((tag, score)))
        self.assertEqual(commits, list(scores.items()))
        self.assertEqual(list(scores), list(plans))
        for tag, plan in plans.items():
            self.assertEqual(scores[tag], self.expected(plan))
            self.assertEqual(scores[tag]["positions"], 10)
        self.assertNotEqual(scores["one"]["kl_divergence"], scores["two"]["kl_divergence"])
        for i in range(3):
            k = self.d.paths(i)["mlp.down_proj.weight"]
            self.assertEqual(self.reader.reads[k, False], 1)
            self.assertEqual(self.reader.reads[k, True], int(i >= 1))

    def test_single_pending_child_or_parent_and_invalid_payload(self):
        for plan in ({self.two:"ALT"}, {}):
            scores = probe.score_plans(self.reader, NS(), self.docs, {"last":plan},
                                       self.load, lambda *_: None)
            self.assertEqual(scores["last"], self.expected(plan))
        invalid = self.load(self.two, "ALT")
        invalid.data = invalid.data[:-1]
        with self.assertRaisesRegex(ValueError, "Invalid KL screening option"):
            probe.score_plans(self.reader, NS(), self.docs, {"bad":{self.two:"ALT"}},
                              lambda *_: invalid, lambda *_: self.fail("partial commit"))

    def test_first_layer_branch_with_multi_chunk_attention(self):
        self.docs.append(dict(label="long", ids=[2, *([7, 5, 23] * 351)]))
        first = self.d.paths(0)["mlp.down_proj.weight"]
        plans = {"parent": {}, "early": {first:"ALT"}}
        with patch.object(bench.data, "LIMIT", 1060):
            scored = probe.score_plans(self.reader, NS(), self.docs, plans,
                                       self.load, lambda *_: None)
            for tag, plan in plans.items():
                self.assertEqual(scored[tag], self.expected(plan))

    def test_tiled_multi_head_against_full_vocab(self):
        h = torch.randn(5, 13, 32).bfloat16()
        head = "embed_tokens.weight"
        values = bench._heads(self.reader, h, head, 4., self.reader.device, vt=11, pt=3)
        self.assertEqual(self.reader.reads[head, False], 7)
        def logits(x, matrix):
            return ((x @ matrix.T / 4).tanh() * 4).double()
        a = logits(h[0], self.source[head])
        for i, (kl, top, _, vocab) in enumerate(values, 1):
            b = logits(h[i], self.parent[head])
            expected = (a.softmax(-1) * (a.log_softmax(-1)-b.log_softmax(-1))).sum(-1)
            torch.testing.assert_close(kl, expected, rtol=2e-6, atol=1e-6)
            self.assertTrue(torch.equal(top, a.argmax(-1) == b.argmax(-1)))
            self.assertEqual(vocab, 67)

    def test_resume_pins_tiles_and_never_retries_after_partial_commit(self):
        job = NS(state={})
        completed = []
        geometry = []

        def partial(reader, job, layout, plans, load, save, device, safe):
            geometry.append(safe)
            save("first", {})
            raise torch.cuda.OutOfMemoryError("synthetic pressure")

        def resumed(reader, job, layout, plans, load, save, device, safe):
            geometry.append(safe)
            save("next", {})

        def commit(tag, metrics):
            completed.append(tag)

        # Simulate a device budget without creating a CUDA context.
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(probe, "device_room", return_value=10*2**30),
              patch.object(probe, "_score", side_effect=partial) as mocked):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                probe.score_plans(self.reader, job, self.docs, {"first":{}, "next":{}},
                                  self.load, commit)
            mocked.assert_called_once()
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(probe, "device_room", return_value=2**30),
              patch.object(probe, "_score", side_effect=resumed)):
            probe.score_plans(self.reader, job, self.docs, {"next":{}}, self.load, commit)
        self.assertEqual(geometry, [False, False])
        self.assertEqual(completed, ["first", "next"])
