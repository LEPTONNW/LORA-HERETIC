# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline synthetic regression tests for output-first selection and phase exports."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from heretic import quant_archive as archive, quant_guard as guard, quant_resume as qr
from heretic import quant_selection as selection, quantization as q
from heretic.quant_measure import schedules
from heretic.quant_search import MODES
from test_iq2_profiles import synthetic_allocator
from test_quant_acceptance import quality
from test_quant_wide import widen


def rank(q):
    return guard.rank(q, policy=guard.OUTPUT_FIRST)


class Decisions(unittest.TestCase):
    def test_four_measurements_all_orders(self):
        rows = dict(fast_q4_k=quality(.9436, 5, 7333, 10000, .03835),
                    fast_drift=quality(.9937, 4, 7177, 10000, .03633),
                    actual_kl=quality(1.0349, 3, 7086, 10000, .03703),
                    block_joint=quality(1.1382, 2, 6988, 10000, .03722))
        for order in itertools.permutations(rows):
            best = order[0]
            for tag in order[1:]:
                if guard.bounded_promotion(rank(rows[tag]), rank(rows[best]), rank(rows[order[0]]),
                                           policy=guard.OUTPUT_FIRST)["passed"]:
                    best = tag
            self.assertEqual(best, "fast_q4_k")
        self.assertFalse(guard.report_gate(rows["fast_drift"], rows["fast_q4_k"], bounded=True)["passed"])
        self.assertTrue(selection.replacement_check(rows["actual_kl"], rows["fast_drift"],
                         rows["fast_q4_k"], policy=guard.OUTPUT_FIRST)["passed"])

    def test_no_tradeoffs_and_exact_ties(self):
        base = quality()
        for passed, candidate in (
            (False, quality(.2, .1, 799, nmse=.001)),
            (False, quality(.40000001, .1, 990, nmse=.001)),
            (True, quality(.39, 10., 800, nmse=.8)),
            (True, quality(.4, 10., 801, nmse=.8)),
            (True, quality(tail=1.99, nmse=.8)),
            (False, quality(tail=2.01, nmse=.001)),
            (True, quality(nmse=.049)),
            (False, quality()),
        ):
            self.assertEqual(guard.output_check(rank(candidate), rank(base))["passed"], passed)
            self.assertEqual(guard.report_gate(base, candidate, bounded=True,
                             policy=guard.OUTPUT_FIRST)["passed"], passed)


@patch.dict(os.environ, HERETIC_GSQ_LEGACY_IQ="0", HERETIC_GSQ_WIDE="1",
            HERETIC_GSQ_ALIGNED="1", HERETIC_GSQ_ADAPTIVE="1", HERETIC_GSQ_FAST_COMPARE="0")
class PhaseExports(unittest.TestCase):
    def test_hq_recovery_with_losing_rco_and_joint(self):
        self._run_phases("high", False)

    def test_balanced_overall_and_phase_leaders_change(self):
        self._run_phases("balanced", True)

    def test_high_plus_keeps_its_suffix(self):
        self._run_phases("high_plus", True)

    def test_post_joint_promotion_and_guard(self):
        for mode,passed in (("high",True),("balanced",False)):
            with self.subTest(mode=mode):
                self._run_phases(mode,True,post=passed)

    def test_post_veto_separate_save_preserves_both(self):
        self._run_phases("high_plus",True,post=False,save_veto=True)

    def _run_phases(self, preset, improve, post=None, save_veto=False):
        profile = "IQ3_S"
        mode = "balanced" if preset=="balanced" else "high"
        written = []
        def encode(handle, profile, name, *, plan, tuning, **kw):
            head = plan["embedding_type"]
            label = (head if tuning.raw else "RCO" if not plan.get("kl") else "RCO-KL") + str(len(written))
            written.append(label)
            handle.write(b"GGUF"+label.encode())
            return dict(plan={"token_embd.weight":head}, target_bpw=3.5,
                        actual_bpw=plan["payload_bpw"], types=plan["counts"])

        def measure(handle, *, label, **kw):
            item = quality(.9436, 4, 7333, 10000, .03835) if label=="fast_q4_k" else (
                quality(1.1382, 2, 6988, 10000, .03722) if label=="block_joint" else
                quality(.9937, 3, 7177, 10000, .03633))
            if improve and not label.startswith("fast_"):
                item = quality(.50, 9, 9000, 10000, .07) if label=="block_joint" else quality(.71, 8, 8000, 10000, .06)
            elif not improve and not label.startswith("fast_") and label!="block_joint":
                item = (quality(1.0349, 4, 7086, 10000, .03703) if label=="actual_kl" else
                        quality(1.10, 2, 7000, 10000, .033))
            item["by_group"] = {}
            item["layers"] *= 60
            return item

        def joint(scratch, **kw):
            scratch.seek(0)
            scratch.write(b"GGUFjoint")
            scratch.truncate()
            return dict(layers=[dict(accepted=True)])

        def inspect(path, profile, **kw):
            self.assertTrue(path.read_bytes().startswith(b"GGUF"))
            return dict(plan=kw.get("existing_plan", {"token_embd.weight":"Q4_K"}))

        def follow_up(job, result):
            from heretic.quant_post import PostJob
            self.assertTrue(job.state["joint_finished"])
            self.assertEqual(job.path(job.state["slot"]+".part").read_bytes(), b"GGUFjoint")
            slot = PostJob(job).slots["b"]
            job.path(slot+".part").write_bytes(b"GGUFrefined")
            scores = quality(.4, 1., 9500, 10000, .02)
            scores.update(by_group={},layers=scores["layers"]*60)
            return slot,dict(plan=result["plan"],quality=scores,sha256=hashlib.sha256(b"GGUFrefined").hexdigest(),
                             refinement=dict(steps=job.state["post_recipe"]["steps"],passed=post,selected="round-1-scale"))

        original = q._publish_manifest
        def interrupt(target, manifest, result, **kw):
            original(target, manifest, result, **kw)
            if result["stage_archive"]["stage"] == "RCO":
                raise KeyboardInterrupt()

        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            root = Path(tmp).resolve()
            rows = widen(solve)
            solve(profile, 3.5)
            (root/"capture.json").write_text("{}")
            with (patch.dict(sys.modules, export31=SimpleNamespace(write_candidate=encode, inspect=inspect),
                             quality_data31=SimpleNamespace(GSQ_STEPS=1, REFIT_STEPS=1),
                             allocate31=SimpleNamespace(solve=solve)),
                  patch.multiple(q, ROOT=root, QUANTIZATION=root/"quantization", CACHE=root/"cache"),
                  patch.object(q, "retain_tokenizer", return_value="tok"),
                  patch.dict(MODES[mode], iterations=1, proposals=0),
                  patch.object(qr, "HOME", root),
                  patch("heretic.quant_measure.second_pass", return_value=(rows, schedules(rows, mode), {})),
                  patch("heretic.quant_report.quality_report", side_effect=measure),
                  patch("heretic.quant_kl.refine", return_value=(None if improve else
                        dict(embedding_type="Q4_K", payload_bpw=3.5, counts={}, kl=True), {}, dict(steps=1))),
                  patch("heretic.quant_block.refine_blocks", side_effect=joint),
                  patch("heretic.quant_post.run",side_effect=follow_up) as follow,
                  patch("heretic.quant_decision._ask",return_value="yes" if save_veto else "no") as ask,
                  patch("heretic.quant_selection.shutil.disk_usage", return_value=SimpleNamespace(free=2**38))):
                job = qr.Job("a"*32, ["--quality",preset,"output",profile,"mock"])
                if post is not None:
                    from heretic.quant_post import policy
                    job.state.update(post_recipe=policy(preset))
                    sys.modules["dense31"].hdr["model.language_model.embed_tokens.weight"] = {"shape":[32,8]}
                job.state.update(quality_policy=guard.VERSION, acceptance_policy=guard.OUTPUT_FIRST)
                job.bind("output",profile,"mock","sig","tok",root,q._TIED,None)
                def start(job):
                    job.benchmark = object()
                    job.export_context = dict(model="gemma4-31b", profile=profile, source="output",
                                              signature="sig", tokenizer="tok", quality_mode=preset)
                    with patch.object(qr, "active", job):
                        return selection.choose(job.path("publish.part"), profile, "mock", root, quality_mode=mode,
                                                plus=object() if preset=="high_plus" else None)
                with patch.object(q,"_publish_manifest",side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
                    start(job)
                job = qr.Job(job.key)
                self.assertEqual(job.state["archive_pending"]["stage"], "RCO")
                if not improve:
                    self.assertEqual(job.state["stage_best"]["tag"], "actual_kl")
                    self.assertEqual(job.state["stage_best"]["slot"], "c")
                self.assertNotIn(job.other(), (job.state["slot"], job.state["stage_best"]["slot"]))
                encoded = list(written)
                result = start(job)
                self.assertEqual(written, encoded)
                self.assertEqual(written[:2], ["Q4_K0", "Q3_K1"])
                self.assertEqual(follow.call_count,int(post is not None))
                self.assertEqual(ask.call_count,int(post is False))
                self.assertEqual(result["plan_selection"]["selected"], "scale_kl" if post else "block_joint" if improve else "fast_q4_k")
                self.assertEqual(result["same_bpw_comparison"]["checked"], [])
                self.assertEqual(job.path("publish.part").read_bytes(), b"GGUFrefined" if post else b"GGUFjoint" if improve else b"GGUFQ4_K0")
                self.assertEqual(set(result["stage_archives"]), set(archive.STAGES))
                job.finish()
                items = list(q.models())
                self.assertEqual(len(items),3+int(save_veto))
                if save_veto:
                    extra, = [(p,m) for _,p,m in items if "stage_archive" not in m]
                    self.assertEqual(extra[0].read_bytes(),b"GGUFrefined")
                    self.assertEqual(extra[1]["save_decision"]["choice"],"yes")
                saved = {m["stage_archive"]["stage"]:p.read_bytes() for _,p,m in items if "stage_archive" in m}
                self.assertEqual(saved["Fast"], b"GGUFQ4_K0")
                self.assertTrue(saved["RCO"].startswith(b"GGUFRCO"))
                if not improve:
                    self.assertTrue(saved["RCO"].startswith(b"GGUFRCO-KL"))
                self.assertEqual(saved["BlockJoint"], b"GGUFjoint")
                for _,p,m in items:
                    self.assertTrue(p.stem.endswith("-"+q.QUALITY_SUFFIX[preset]))
                    self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), m["sha256"])
                    self.assertEqual(p.stat().st_nlink,1)
                    self.assertEqual(json.loads(p.with_suffix(".gguf.json").read_bytes()),m)
