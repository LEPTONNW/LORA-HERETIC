# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small CPU fixtures for the adaptive Fast capture, floors and embedding comparison."""
import os
import sys
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_calibration as cal, quant_gemma as gemma, quant_sources as qs
from heretic import quant_policy, quantization as q
from heretic.quant_search import feedback_weights, fingerprint
from heretic.quant_selection import choose
from test_iq2_profiles import synthetic_allocator
from test_quant_guards import quality
from test_quant_wide import widen


@patch.dict(os.environ, HERETIC_GSQ_WIDE="1", HERETIC_GSQ_ADAPTIVE="1",
            HERETIC_GSQ_ALIGNED="1", HERETIC_GSQ_LEGACY_IQ="0")
class AdaptiveTests(TestCase):
    def test_fast_native_rows_keep_both_metrics_and_intact_byte_layout(self):
        from heretic import quant_fast
        w = torch.ones(5, 2)
        w[-1] = 0
        custom = w + 1
        proposed = w + torch.tensor([[.5,.5],[0,1.1],[3,.5],[1,1],[.5,.5]])
        # Two entire GGML blocks per row, including the half scale.
        for width in (82,110):
            packed = torch.arange(10*width).to(torch.uint8).view(10,width)
            other = 255-packed
            with patch.object(quant_fast, "native_rows", return_value=(proposed, other)):
                outputs = [quant_fast.compete(
                    w,torch.ones(2),torch.eye(2),torch.tensor([[0.,1.]]),NS(),
                    (custom,packed,torch.full((4,),10.)),pack=pack) for pack in (True,False)]
            result, raw, stats = outputs[0]
            self.assertTrue(torch.equal(result,outputs[1][0]))
            self.assertIsNone(outputs[1][1])
            self.assertTrue(torch.equal(raw[:2],other[:2]))
            self.assertTrue(torch.equal(raw[2:],packed[2:]))
            self.assertEqual(int(stats[4]),1)

    @patch.dict(os.environ, HERETIC_GSQ_FAST_COMPARE="1")
    def test_two_fast_proposals_reuse_files_and_reject_regression(self):
        with TemporaryDirectory() as root, synthetic_allocator(Path(root)) as solve:
            folder = Path(root)
            rows = widen(solve)
            for i,row in enumerate(rows):
                for bins in row["train_batches"]:
                    bins[1] *= .05 if i % 3 else 1.
            (folder/"sensitivity.json").write_text(json.dumps(rows))
            (folder/"capture.json").write_text("{}")
            original = solve("IQ2_S", 2.75)
            calls = []
            def encode(handle, profile, name, *, plan, reuse, **kw):
                self.assertLessEqual(sum(not f.closed for f in calls),1)
                if calls:
                    self.assertIsNotNone(reuse)
                    self.assertFalse(reuse.closed)
                calls.append(handle)
                self.assertEqual(plan["bytes"], original["bytes"])
                return dict(plan={"token_embd.weight":plan["embedding_type"]},
                            target_bpw=2.75, actual_bpw=plan["payload_bpw"], types={})
            def evaluate(handle, *, label, reference):
                kl = {"fast_q3_k":.4, "fast_q4_k":.3, "fast_q4_k_plain":.2,
                      "fast_drift":.15, "fast_tail":.1}[label]
                value = quality(kl=kl, hits=257 if label=="fast_tail" else 258)
                value["selection"]["token_ids_sha256"] = "same"
                value["by_group"] = {}
                value["layers"] = [dict(selection_hidden_state_nmse=.02+(i%7)*.01,
                                        hidden_state_nmse=.03) for i in range(60)]
                return value
            with (patch.dict(sys.modules, export31=NS(write_candidate=encode),
                             quality_data31=NS(GSQ_STEPS=1, REFIT_STEPS=1), allocate31=NS(solve=solve)),
                  patch("heretic.quant_report.quality_report",side_effect=evaluate),
                  patch("heretic.quant_selection._publish_bytes"),
                  patch("heretic.quant_selection.shutil.disk_usage",return_value=NS(free=2**38))):
                result = choose(folder/"mock","IQ2_S","mock",folder)
            self.assertEqual(len(calls),5)
            self.assertTrue(all(f.closed for f in calls))
            self.assertFalse(result["embedding_imatrix"])
            self.assertEqual(result["plan_selection"]["fast_winner"],"fast_drift")
            self.assertFalse(result["plan_selection"]["candidates"][-1]["promoted"])

    def test_limit_tail_mass(self):
        v = torch.ones(21504)
        v[:3] = torch.tensor([300000., 50000., 10000.])
        normalized = v/v.mean()
        weights = quant_policy.channel_weights(v)
        self.assertGreater(weights.max(), 64)
        lost = (normalized-weights).clamp_min(0).sum()/normalized.sum()
        self.assertAlmostEqual(float(lost), .05, places=5)
        with patch.dict(os.environ, HERETIC_GSQ_ADAPTIVE="0"):
            self.assertEqual(quant_policy.channel_weights(v).max(), 64)
        torch.testing.assert_close(quant_policy.channel_weights(torch.zeros(200)),
                                   torch.ones(200), atol=0., rtol=2e-7)

    def test_feedback_uses_only_matching_head_weights(self):
        row = dict(layer=0, name="q", types={"a": {"validation": .2}, "b": {"validation": .3}})
        def candidate(weighted, kind, score):
            return dict(plan={gemma.HEAD: "Q3_K", "q": kind}, rank=(score,),
                        drift=[0.], embedding_imatrix=weighted)
        history = [candidate(True, "b", .3), candidate(False, "a", .1)]
        self.assertEqual(feedback_weights([row], history, 1), [1.])
        history.append(candidate(False, "b", .2))
        self.assertGreater(feedback_weights([row], history, 1)[0], 1.)

    def test_corpus_and_answer_sampling(self):
        counts = cal.LAYOUTS[cal.FAST_MIX]
        tk = NS(encode=lambda s, **kw: NS(ids=[1] * (2 if s == "<turn|>\n" else 9)))
        def data(i, n):
            return np.arange(n*1024, dtype=np.int32).reshape(n,1024) + (i+1)*500000
        web = {k: data(i, counts[k]) for i,k in enumerate(cal.WEB)}
        indices = {src["name"]: i+4 for i,src in enumerate(qs._sources())}
        def cached(src, *_):
            n = src["count"]
            return data(indices[src["name"]], n), dict(documents=[{}]*n)
        stub = tk, web, dict(license="test", topics="test", tokenizer="test")
        with (patch.object(cal, "web_cache", return_value=stub),
              patch.object(qs, "_cached", side_effect=cached),
              patch.object(cal, "_local", side_effect=AssertionError("unexpected local data"))):
            (ids, pos, seg), info = cal.build(None, "high", recipe=cal.FAST_MIX)
        self.assertEqual(info["tokens"], 1048576)
        self.assertEqual(counts["kor_Hang"], 204)
        self.assertEqual(info["stack_tokens"], 262144)
        self.assertEqual(info["context_windows"], {"1024":512,"128":171,"256":171,"512":170})
        self.assertEqual(info["chat_windows"], 512)
        samples = cal.fast_samples(seg)
        self.assertEqual(len(samples), 512)
        self.assertEqual(samples, cal.fast_samples(seg))
        for row, hits in samples.items():
            self.assertEqual(len(set(hits)), 4)
            self.assertTrue(all(ids[row, h+1] > 1 and pos[row,h] >= 39 for h in hits))
            self.assertTrue(all(seg[row,h+1] == seg[row,h] for h in hits))

    def test_default_budgets_rebalance_and_ara_protection(self):
        with TemporaryDirectory() as root, synthetic_allocator(Path(root)) as solve:
            rows = widen(solve)
            for profile in gemma.MINIMUM:
                target = q.TARGETS[profile]
                plan = solve(profile, target)
                self.assertEqual(plan["bytes"], plan["alternative"]["bytes"])
                for c in (plan,plan["alternative"]):
                    self.assertTrue(0 <= target-c["payload_bpw"] < .0001)
                    gemma.validate(profile,c["plan"],floors=c["projection_floors"])
                self.assertTrue(q.current_plan(Path(root)/f"plan-{profile}.json", profile))
                with patch.dict(os.environ, HERETIC_GSQ_ADAPTIVE="0"):
                    self.assertFalse(q.current_plan(Path(root)/f"plan-{profile}.json", profile))
            costs = np.tile(np.arange(len(gemma.WIDE_ORDER)), (len(rows),1))
            old = {r["name"]: "IQ3_S" for r in rows if r["name"].endswith("down_proj.weight")}
            protected = {k for k in old if ".42." in k or ".53." in k}
            new = gemma.rebalance("IQ2_S", rows, costs, old, protected)
            self.assertTrue(all(new[k] == "IQ3_S" for k in protected))
            self.assertEqual(sum(new.get(k) == "IQ3_XXS" for k in old), 10)
            for i in (52,57):
                for role in ("q_proj","k_proj"):
                    self.assertEqual(new[f"model.language_model.layers.{i}.self_attn.{role}.weight"],"IQ3_S")

    def test_fast_head_comparison_uses_same_decoder_and_guards_top1(self):
        with TemporaryDirectory() as root, synthetic_allocator(Path(root)) as solve:
            folder = Path(root)
            widen(solve)
            solve("IQ2_S", 2.75)
            (folder/"capture.json").write_text("{}")
            for hits in (257, 260):
                calls = []
                def encode(handle, profile, name, *, plan, **kw):
                    calls.append(plan)
                    if len(calls) == 3:
                        self.assertIsNotNone(kw["reuse"])
                        self.assertIs(plan["embedding_imatrix"], False)
                        self.assertEqual(plan["plan"], calls[0]["plan"])
                        self.assertNotEqual(fingerprint(plan), fingerprint(calls[0]))
                    return dict(plan={"token_embd.weight":plan["embedding_type"]},
                                target_bpw=2.75, actual_bpw=plan["payload_bpw"], types={})
                def evaluate(handle, *, label, reference):
                    value = quality(kl={"fast_q3_k":.3,"fast_q4_k":.4,"fast_q3_k_plain":.2}[label],
                                    hits=hits if label.endswith("_plain") else 258)
                    value["selection"]["token_ids_sha256"] = "same"
                    value["by_group"] = {}
                    return value
                with (patch.dict(sys.modules, export31=NS(write_candidate=encode),
                                 quality_data31=NS(GSQ_STEPS=1, REFIT_STEPS=1)),
                      patch("heretic.quant_report.quality_report",side_effect=evaluate),
                      patch("heretic.quant_selection._publish_bytes"),
                      patch("heretic.quant_selection.shutil.disk_usage",return_value=NS(free=2**38))):
                    result = choose(folder/"mock","IQ2_S","mock",folder)
                self.assertEqual(len(calls), 3)
                self.assertEqual(result["embedding_imatrix"], hits < 258)
                self.assertEqual(result["plan_selection"]["fast_winner"],
                                 "fast_q3_k" if hits < 258 else "fast_q3_k_plain")
