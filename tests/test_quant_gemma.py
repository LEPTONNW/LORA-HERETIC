# SPDX-License-Identifier: AGPL-3.0-or-later
"""Use the native Gemma matrix dimensions and synthetic sensitivities only."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from heretic import quant_gemma as gemma, quantization as q
from heretic.quant_adjacent import neighborhoods
from heretic.quant_budget import WIDE_ORDER, WIDE_PROFILES
from heretic.quant_measure import schedules
from heretic.quant_search import Search, feedback_weights
from heretic.quant_selection import choose
from test_iq2_profiles import synthetic_allocator
from test_quant_selection import quality
from test_quant_wide import widen


@patch.dict(os.environ, {"HERETIC_GSQ_LEGACY_IQ": "0", "HERETIC_GSQ_WIDE": "1"})
class GemmaEmbeddingTests(TestCase):
    def test_default_budgets_floor_and_kl_neighbors(self):
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            rows = widen(solve)
            sizes = solve.__globals__["gguf"].GGML_QUANT_SIZES
            for profile in WIDE_PROFILES:
                with self.subTest(profile=profile):
                    target = q.TARGETS[profile]
                    a = solve(profile, target)
                    b = a["alternative"]
                    path = Path(tmp)/f"plan-{profile}.json"
                    self.assertTrue(q.current_plan(path, profile))
                    with patch.dict(os.environ, {"HERETIC_GSQ_LEGACY_IQ": "1"}):
                        self.assertFalse(q.current_plan(path, profile))
                    self.assertEqual(a["bytes"], b["bytes"])
                    self.assertEqual(a["projection_floors"], b["projection_floors"])
                    self.assertLessEqual(a["payload_bpw"], target)
                    self.assertLess(target - a["payload_bpw"], .0001)
                    for c, head in zip((a, b), gemma.HEADS):
                        plan = c["plan"]
                        self.assertEqual(head, plan[gemma.HEAD])
                        self.assertEqual(c["elements"][head], sum(
                            r["n"] for r in rows if plan[r["name"]] == head))
                        self.assertEqual(sum(c["elements"].values()), q.MATRIXSIZE)
                        self.assertFalse({"IQ1_S", "IQ1_M"} & set(plan.values()))
                        if profile != "IQ2_XS":
                            self.assertNotIn("IQ2_XXS", plan.values())
                        if profile == "IQ2_M":
                            self.assertNotIn("Q8_0", c["projection_floors"].values())
                        if profile in ("IQ2_S", "IQ2_M"):
                            for r in rows:
                                k = r["name"]
                                if k.endswith(("o_proj.weight", "v_proj.weight")):
                                    self.assertGreaterEqual(WIDE_ORDER.index(plan[k]), WIDE_ORDER.index("IQ3_S"))
                        for row in rows:
                            name = row["name"]
                            block, size = sizes[plan[name]]
                            self.assertEqual(c["matrix_bytes"][name], row["n"]//block*size)
                        floors = c["projection_floors"]
                        exclude = {k for k, v in floors.items() if plan[k] == v}
                        for move in neighborhoods(rows, plan, exclude, profile):
                            self.assertNotIn(gemma.HEAD, move)
                            gemma.validate(profile, {**plan, **move}, floors=floors)
                    # A stale plan must never silently omit one of the two trials.
                    b["embedding_type"] = "Q3_K"
                    path.write_text(json.dumps(a))
                    self.assertFalse(q.current_plan(path, profile))

    def test_fast_winner_starts_rco_and_replays(self):
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            rows = widen(solve)
            labels = {r["name"]: ("embedding" if r["layer"] == 60 else
                                  "mlp" if ".mlp." in r["name"] else "attention") for r in rows}
            quality_stub = {"layers": [{"selection_hidden_state_nmse": .002}] * 60}
            for mode, profile, head in (("balanced","IQ2_M","Q3_K"), ("high","IQ3_XS","Q4_K")):
                plan = solve(profile, q.TARGETS[profile])
                winning = plan if head == "Q3_K" else plan["alternative"]
                previous = None
                for replay in (False, True):
                    s = Search(mode, 0, rows, plan, None if replay else solve, clock=lambda:0)
                    s.policies, s.groups = schedules(rows, mode), labels
                    s.config = dict(s.config, iterations=1, proposals=0)
                    if replay:
                        s.solutions = json.loads(json.dumps(previous))
                    it = s.propose()
                    for expected in gemma.HEADS:
                        tag, candidate = next(it)
                        self.assertEqual(tag, "fast_" + expected.lower())
                        self.assertTrue(s.raw)
                        self.assertEqual(sum(g["bytes"] for g in candidate["group_budgets"].values()),
                                         plan["bytes"] - plan["fixed_f32_bytes"])
                        rank = (.1 if expected == head else .4, .2, .3, .1, .002)
                        s.observe(candidate, rank, quality_stub, 4., 1.)
                    tag, seed = next(it)
                    self.assertFalse(s.raw)
                    self.assertEqual(tag, "joint_gsq")
                    self.assertEqual(seed["plan"], winning["plan"])
                    self.assertEqual(seed["group_budgets"], gemma.with_groups(winning, rows, labels)["group_budgets"])
                    self.assertEqual(len(feedback_weights(rows, s.history, 1)), 411)
                    for _, candidate in it:
                        self.assertEqual(candidate["plan"][gemma.HEAD], head)
                        self.assertEqual(candidate["bytes"], winning["bytes"])
                    previous = s.solutions

    def test_fast_publication_uses_selection_scores_not_report(self):
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            root = Path(tmp)
            widen(solve)
            solve("IQ2_S", 2.75)
            (root/"capture.json").write_text("{}")
            def encode(handle, profile, name, *, plan, **kwargs):
                return dict(plan={"token_embd.weight":plan["embedding_type"]},
                            target_bpw=2.75, actual_bpw=plan["payload_bpw"], types=plan["counts"])
            def measure(handle, *, label, reference):
                preferred = label == "fast_q4_k"
                dev = quality(.12 if preferred else .22)
                dev["metrics"]["kl_p95"] = .5
                return dict(selection=dev, metrics=quality(.5 if preferred else .01)["metrics"],
                            layers=[dict(selection_hidden_state_nmse=.02)])
            with (patch.dict(sys.modules, export31=SimpleNamespace(write_candidate=encode),
                             quality_data31=SimpleNamespace(GSQ_STEPS=1, REFIT_STEPS=1)),
                  patch("heretic.quant_report.quality_report", side_effect=measure),
                  patch("heretic.quant_selection._publish_bytes") as publish,
                  patch("heretic.quant_selection.shutil.disk_usage", return_value=SimpleNamespace(free=2**38))):
                result = choose(root/"mock", "IQ2_S", "mock", root)
            publish.assert_called_once()
            self.assertEqual(result["embedding_type"], "Q4_K")
            self.assertEqual(result["plan_selection"]["fast_winner"], "fast_q4_k")
            self.assertEqual(result["plan_selection"]["selected"], "fast_q4_k")

    def test_resume_inside_second_head_and_before_kl(self):
        self._check_head_resume(False)

    @patch.dict(os.environ, HERETIC_GSQ_ADAPTIVE="1", HERETIC_GSQ_ALIGNED="1")
    def test_resume_inside_plain_head_and_before_kl(self):
        self._check_head_resume(True)

    @patch.dict(os.environ, HERETIC_GSQ_ADAPTIVE="1", HERETIC_GSQ_ALIGNED="1",
                HERETIC_GSQ_FAST_COMPARE="1")
    def test_resume_during_decoder_comparison_before_kl(self):
        self._check_head_resume(True, True)

    @patch.dict(os.environ, HERETIC_GSQ_ADAPTIVE="1", HERETIC_GSQ_ALIGNED="1",
                HERETIC_GSQ_FAST_COMPARE="1")
    def test_depth_winner_resumes_during_encoding_and_before_kl(self):
        self._check_head_resume(True, True, depth=True)

    @patch.dict(os.environ, HERETIC_GSQ_ADAPTIVE="1", HERETIC_GSQ_ALIGNED="1",
                HERETIC_GSQ_FAST_COMPARE="1")
    def test_scaled_depth_winner_resumes_before_kl(self):
        self._check_head_resume(True, True, depth=True, profile="IQ3_S")

    def _check_head_resume(self, adaptive, extra=False, depth=False, profile="IQ2_S"):
        target = q.TARGETS[profile]
        from heretic import quant_guard, quant_resume
        from heretic.quant_search import MODES
        encoded = []
        def encode(handle, profile, name, *, plan, tuning, **kw):
            head = plan["embedding_type"]
            encoded.append((head, tuning.raw, bool(tuning.reencode)))
            if adaptive and len(encoded) in (3, 4):
                self.assertIs(plan["embedding_imatrix"], False)
                self.assertIsNotNone(kw["reuse"])
            if len(encoded) == (7 if depth else 4 if extra else 3 if adaptive else 2):
                raise KeyboardInterrupt()
            handle.write(head.encode())
            return dict(plan={"token_embd.weight":head}, target_bpw=target,
                        actual_bpw=plan["payload_bpw"], types=plan["counts"])
        def evaluate(handle, *, label, reference):
            dev = quality({"fast_q4_k": .1, "fast_q4_k_plain": .08, "fast_drift": .07,
                           "fast_depth":.065, "fast_depth_wide":.055}.get(label, .3))
            dev["metrics"]["kl_p95"] = .5
            return dict(selection=dev, metrics=dev["metrics"], by_group={},
                        layers=[dict(selection_hidden_state_nmse=.02+(i%7)*.01, hidden_state_nmse=.03)
                                for i in range(60)])
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            root = Path(tmp).resolve()
            rows = widen(solve)
            if extra:
                for i, row in enumerate(rows):
                    for bins in row["train_batches"]:
                        bins[1] *= .05 if i % 3 else 1.
                (root/"sensitivity.json").write_text(json.dumps(rows))
            solve(profile, target)
            (root/"capture.json").write_text("{}")
            with (patch.dict(sys.modules, export31=SimpleNamespace(write_candidate=encode),
                             quality_data31=SimpleNamespace(GSQ_STEPS=1, REFIT_STEPS=1),
                             allocate31=SimpleNamespace(solve=solve)),
                  patch.dict(MODES["high"], iterations=1, proposals=0),
                  patch.object(quant_resume, "HOME", root),
                  patch("heretic.quant_measure.second_pass", return_value=(rows, schedules(rows, "high"), {})),
                  patch("heretic.quant_report.quality_report", side_effect=evaluate),
                  patch("heretic.quantization.models", return_value=[]),
                  patch("heretic.quant_kl.refine", side_effect=[KeyboardInterrupt, (None, {}, dict(steps=0))]),
                  patch("heretic.quant_block.refine_blocks", return_value=dict(layers=[])),
                  patch("heretic.quant_selection._publish_bytes"),
                  patch("heretic.quant_selection.shutil.disk_usage", return_value=SimpleNamespace(free=2**38))):
                job = quant_resume.Job("a"*32, ["--quality","high","output",profile,"mock"])
                if depth:
                    from heretic.quant_depth import recipe
                    job.state["depth_recipe"] = recipe(profile, target)
                    sys.modules["dense31"].cfg = root
                job.state["quality_policy"] = quant_guard.VERSION
                job.bind("output",profile,"mock","sig","tok",root,q._TIED,None)
                args = (job.path("publish.part"), profile, "mock", root)
                for _ in range(2):
                    with patch.object(quant_resume, "active", job), self.assertRaises(KeyboardInterrupt):
                        choose(*args, quality_mode="high")
                    job = quant_resume.Job(job.key)
                count = len(encoded)
                with patch.object(quant_resume, "active", job):
                    result = choose(*args, quality_mode="high")
                self.assertEqual(len(encoded), count)
                expected = [("Q3_K",True,False)] + [("Q4_K",True,False)]*(5 if extra else 3 if adaptive else 2)
                if depth:
                    expected.extend([("Q4_K",True,False)]*2)
                    self.assertEqual(len(result["projection_floors"]), 410)
                    self.assertIn("IQ1_S",result["iq_formats"])
                    self.assertEqual(result["plan_selection"]["depth_recipe"], recipe(profile, target))
                    self.assertAlmostEqual(result["plan_selection"]["depth_scale"], target/2.75)
                expected.append(("Q4_K",False,True))
                self.assertEqual(encoded[:len(expected)], expected)
                tag = "fast_depth_wide" if depth else "fast_drift" if extra else "fast_q4_k_plain" if adaptive else "fast_q4_k"
                self.assertEqual(result["plan_selection"]["selected"], tag)
                self.assertEqual(result["plan_selection"]["fast_winner"], tag)
                if adaptive:
                    self.assertIs(result["embedding_imatrix"], False)
                self.assertEqual(result["embedding_type"], "Q4_K")

    def test_manual_and_legacy_cache_isolation(self):
        self.assertEqual(q.allocator_signature(), q._TIED)
        self.assertTrue(q._compatible_allocator(q._WIDE, q._TIED))
        self.assertFalse(q._compatible_allocator("unknown", q._TIED))
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            widen(solve)
            manual = solve("IQ2_S", 2.91)
            path = Path(tmp)/"plan-IQ2_S.json"
            self.assertTrue(q.current_plan(path, "IQ2_S", target_bpw=2.91))
            self.assertEqual(manual["plan"][gemma.HEAD], "Q8_0")
            with patch.dict(os.environ, {"HERETIC_GSQ_LEGACY_IQ": "1"}):
                legacy = solve("IQ2_S", 2.75)
                legacy["allocator_signature"] = q._WIDE
                path.write_text(json.dumps(legacy))
                self.assertTrue(q.current_plan(path, "IQ2_S"))
            self.assertFalse(q.current_plan(path, "IQ2_S"))
