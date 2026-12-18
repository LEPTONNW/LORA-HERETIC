# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU fixtures only. No model weights, external downloads or live job files."""
import hashlib
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_calibration as cal, quant_gemma as gemma, quant_guard as guard
from heretic import quant_report as report, quant_sources as sources, quantization as q
from heretic.quant_search import Search
from test_iq2_profiles import synthetic_allocator
from test_quant_guards import quality
from test_quant_wide import widen


@patch.dict(os.environ, HERETIC_GSQ_ALIGNED="1", HERETIC_GSQ_LEGACY_IQ="0", HERETIC_GSQ_WIDE="1")
class AlignmentTests(TestCase):
    def test_skip_only_unscored_suffixes(self):
        mask = torch.zeros((9, 100), dtype=torch.bool)
        mask[range(9), [23, 41, 6, 11, 12, 85, 12, 7, 4]] = True
        self.assertEqual([end for _, end in report._chunks(mask)], [42, 86, 5])
        with patch.dict(os.environ, HERETIC_GSQ_ALIGNED="0"):
            self.assertEqual([end for _, end in report._chunks(mask)], [100] * 3)

    def test_corpus_split_and_resume_compatibility(self):
        with patch.dict(sys.modules), patch.object(sys, "path", [str(q.TOOLS), *sys.path]):
            # quality_data31 captures the sensitivity mode at import.
            sys.modules.pop("quality_data31", None)
            selection, final = report._sets()
            self.assertEqual(len({r[1] for r in selection + final}), 192)
            self.assertEqual(Counter(r[0] for r in selection),
                             dict(ko=16, code=16, en=12, math=8, ja=6, zh=6))
            self.assertEqual(Counter(r[0] for r in final),
                             dict(ko=32, code=32, en=24, math=16, ja=12, zh=12))
            with patch.dict(os.environ, HERETIC_GSQ_ALIGNED="0"):
                self.assertEqual(report._sets(), (selection[:8], final[:24]))
                job = NS(state=dict(identity={}, joint_recipe=cal.PUBLIC, kl_recipe=cal.PUBLIC))
                cal.enable_for_new_job(job, "high", None)
                self.assertEqual(job.state["kl_recipe"], cal.PUBLIC)
                self.assertTrue(q._compatible_allocator(q._PREVIOUS_TIED, q.allocator_signature()))

    def test_mixed_corpus_coverage_and_positions(self):
        tk = NS(encode=lambda text, **kw: NS(ids=[1] * (2 if text == "<turn|>\n" else 10)))
        layout = cal.LAYOUTS[cal.ALIGNED]
        corpus = {}
        for i, (name, n) in enumerate(layout.items()):
            corpus[name] = (np.arange(n * 1024, dtype=np.int32) + 1000 + i * 200000).reshape(n, 1024)
        info = dict(tokenizer="id", license="x", topics={})
        web = {k: corpus[k] for k in cal.WEB}
        public = {k: a for k, a in corpus.items() if k not in web}
        with (patch.object(cal, "web_cache", return_value=(tk, web, info)),
              patch.object(sources, "public_windows", return_value=(public, {})) as fetch):
            for mode, count in (("balanced", 256), ("high", 512)):
                (ids, pos, seg), meta = cal.build(None, mode, recipe=cal.ALIGNED)
                self.assertEqual(fetch.call_args.kwargs, {"aligned": True})
                self.assertEqual(ids.shape, (count, 1024))
                self.assertEqual(meta["stack_tokens"], count * 256)
                self.assertEqual(meta["windows"]["kor_Hang"], count * 102 // 512)
                self.assertEqual(len(meta["chat_windows"]), count // 2)
                self.assertEqual(np.flatnonzero(seg[:, -1]).tolist(), meta["chat_windows"])
                sampled = np.asarray(meta["chat_positions"])
                self.assertEqual(len(set(sampled)), 64)
                for index in meta["chat_windows"]:
                    self.assertTrue(np.array_equal(pos[index], np.arange(1024) % 128))
                    self.assertTrue(np.array_equal(seg[index], np.arange(1024) // 128))
                    self.assertTrue(np.all(ids[index][sampled + 1] >= 1000))
                    self.assertEqual(pos[index, sampled[0]], 39)
                if mode == "high":
                    schedule = cal.kl_schedule(meta, 32)
                    self.assertEqual(sorted(sum(schedule["batches"], [])), list(range(512)))
                    for batch in [*schedule["batches"], schedule["comparison"]]:
                        self.assertEqual(len(batch), 16)
                        self.assertEqual(sum(i in meta["chat_windows"] for i in batch), 8)

    def test_public_source_counts(self):
        def cached(s, *_):
            return np.zeros((s["count"], 1), np.int32), dict(documents=[{}] * s["count"])
        with patch.object(sources, "_cached", cached):
            for balanced in (True, False):
                groups, _ = sources.public_windows(None, None, None, balanced, aligned=True)
                for name, a in groups.items():
                    self.assertEqual(len(a), cal.LAYOUTS[cal.ALIGNED][name] // (2 if balanced else 1))

    def test_late_qk_on_both_heads_with_original_budgets(self):
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            widen(solve)
            for profile in gemma.LATE_QK:
                minimum = gemma.scaled("IQ2_S", profile)
                target = q.TARGETS[profile]
                layout = solve(profile, target)
                path = Path(tmp) / f"plan-{profile}.json"
                self.assertTrue(q.current_plan(path, profile))
                with patch.dict(os.environ, HERETIC_GSQ_ALIGNED="0"):
                    self.assertFalse(q.current_plan(path, profile))
                for plan in (layout, layout["alternative"]):
                    self.assertTrue(0 <= target - plan["payload_bpw"] < .0001)
                    order = gemma.grid(profile)
                    for i in range(50, 60):
                        for role in ("q", "k"):
                            key = f"model.language_model.layers.{i}.self_attn.{role}_proj.weight"
                            self.assertGreaterEqual(order.index(plan["plan"][key]), order.index(minimum))

    def test_prevent_lower_score_overriding_worse_top1_and_drift(self):
        before = quality(.418275, 2.18515, 269, .038119)
        after = quality(.404724, 2.03255, 266, .040061)
        old, new = map(guard.rank, (before, after))
        self.assertLess(new, old)
        self.assertEqual(guard.promotion(new, old, strict=True), (False, ["disagreement", "hidden_nmse"]))
        self.assertTrue(guard.promotion(new, old, strict=False)[0])
        search = Search("balanced", 0, [], {}, None, clock=lambda: 0)
        search.policies = {"ready": True}
        search.raw = True
        self.assertTrue(search.observe(dict(plan={"a": 1}), old, before, 1, 1))
        search.raw = False
        self.assertFalse(search.observe(dict(plan={"a": 2}), new, after, 1, 1))
        self.assertEqual(search.winning_layout, {"a": 1})
        best = quality(.4, 2., 270, .037)
        self.assertTrue(search.observe(dict(plan={"a": 3}), guard.rank(best), best, 1, 1))
        self.assertEqual(search.winning_layout, {"a": 3})

    def test_only_rescore_verified_legacy_gguf(self):
        identity = dict(signature="model", tokenizer="tok")
        result = dict(actual_bpw=2.75, quality=quality(.5))
        meta = dict(identity, actual_bpw=2.75, sha256=hashlib.sha256(b"old").hexdigest(),
                    quality=dict(quality(), input_set="quality_data31.REPORT", sequences=24))
        calls = []
        def measure(item, path):
            calls.append(item)
            return quality(.4)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "file.gguf"
            path.write_bytes(b"old")
            items = [({"id": "old"}, path, meta)]
            verdict = guard.compare_files(result, identity, items, remeasure=measure)
            self.assertFalse(verdict["passed"])
            self.assertTrue(verdict["checked"][0]["remeasured"])
            self.assertEqual(verdict["checked"][0]["regressions"], ["kl"])
            meta["sha256"] = "invalid"
            with self.assertRaises(ValueError):
                guard.compare_files(result, identity, items, remeasure=measure)
            self.assertEqual(calls, [{"id": "old"}])
            self.assertEqual(path.read_bytes(), b"old")
