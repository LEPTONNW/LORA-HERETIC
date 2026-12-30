# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU-only synthetic checks for block choice, search and publication."""
import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from heretic import quant_block as block, quant_guard as guard, quant_selection as selection
from heretic.quant_search import Search


def quality(kl=.4, tail=2., hits=800, n=1000, nmse=.05):
    metrics = dict(kl_divergence=kl, kl_p95=tail, top1_matches=hits, positions=n,
                   top1_agreement_pct=100*hits/n, vocabulary=262144, unit="nats",
                   kl_direction="source || gguf")
    return dict(schema=2, source_files=["synthetic"], device="cpu", source_dtype="BF16",
                evaluation="synthetic", input_set="report", token_ids_sha256="heldout",
                selection=dict(metrics=metrics.copy(), token_ids_sha256="selection"),
                metrics=metrics, layers=[dict(hidden_state_nmse=nmse, selection_hidden_state_nmse=nmse)])


class Limits(unittest.TestCase):
    def test_caps_inclusive_and_not_rounded_to_one_token(self):
        old = quality()
        for allowed, candidate in (
            (True, quality(.401, 2.005, 799, nmse=.04)),
            (False, quality(.40100001, nmse=.04)),
            (False, quality(tail=2.00500001, nmse=.04)),
            (False, quality(hits=798, nmse=.04)),
            (True, quality(.399, nmse=.05)),
            (False, quality(.399, nmse=.0501)),
            (False, quality()),
        ):
            with self.subTest(metrics=candidate["metrics"]):
                self.assertEqual(guard.report_gate(old, candidate, bounded=True)["passed"], allowed)
        small = guard.report_gate(quality(hits=266,n=336), quality(hits=265,n=336,nmse=.03), bounded=True)
        self.assertIn("disagreement", small["reasons"])

    def test_relative_gain_joint_rule_and_strict_score(self):
        for candidate, allowed in (
            (quality(.40001, nmse=.0495), True),
            (quality(.40001, nmse=.049501), False),
            (quality(.40001, tail=1.8, hits=799, nmse=.049), True),
            (quality(.40001, tail=1.8, hits=799, nmse=.049001), False),
            (quality(.38, tail=2.0001, hits=799, nmse=.0493), False),
        ):
            check = guard.report_gate(quality(), candidate, bounded=True)
            self.assertLess(check["score_delta"], 0)
            self.assertEqual(check["passed"], allowed)
        lost = guard.report_gate(quality(), quality(.401,nmse=.0495), bounded=True)
        self.assertEqual(lost["reasons"], ["score"])
        zero = guard.report_gate(quality(nmse=0), quality(.4001,tail=1.,nmse=0), bounded=True)
        self.assertFalse(zero["passed"])
        with self.assertRaises(ValueError):
            guard.report_gate(quality(), quality(nmse=float("nan")), bounded=True)
        with self.assertRaises(ValueError):
            guard.report_gate(quality(), dict(quality(),token_ids_sha256="other"), bounded=True)

    def test_initial_anchor_survives_replay_and_rejects_drift(self):
        qs = [quality(), quality(.4007,nmse=.045), quality(.4014,nmse=.04)]
        a,b,c = [guard.rank(q) for q in qs]
        self.assertTrue(guard.bounded_check(c,b)["passed"])
        self.assertFalse(guard.bounded_promotion(c,b,a)["passed"])
        for ranks in ([a,b,c], json.loads(json.dumps([a,b,c]))):
            s = Search("balanced", 0, [], {}, None, clock=lambda:0)
            s.bounded = True
            s.policies = {}
            chosen = [s.observe(dict(plan={"x":i}), tuple(r), q, 1, 1)
                      for i,(r,q) in enumerate(zip(ranks,qs))]
            self.assertEqual(chosen, [True,True,False])
            self.assertEqual(s.winning_layout, {"x":1})
        self.assertFalse(guard.promotion(b,a,strict=True)[0])


class BlockChoice(unittest.TestCase):
    def test_separate_payloads_and_score_ties(self):
        def packed(v):
            data = np.full((2,1,2),v,dtype=np.uint8)
            return {"o":block.Packed(data,None,(2,1),1)}
        def filter_rows(index, state, orig, filtered, device):
            filtered["o"].data[0] = orig["o"].data[0]
            return {"o":1}, {"o":1}
        for full, filtered, expected in ((.8,.9,"rows"), (.9,.8,"rows"), (.8,.8,"rows"),
                                         (.6,1.2,"original"),
                                         (1.1,.8,"rows"), (1.1,1.,"original")):
            orig, proposal = packed(0), packed(1)
            with patch.object(block,"guard_block_rows",side_effect=filter_rows):
                winner, score, changed, info = block.compare_block(
                    0,{},orig,proposal,"cpu",1.,full,{"o":2},lambda x:filtered)
            self.assertEqual(info["selected"],expected)
            self.assertEqual(score,min(1.,filtered))
            self.assertTrue((orig["o"].data==0).all() and (proposal["o"].data==1).all())
            self.assertEqual(changed["o"],{"rows":1,"original":0}[expected])
            if expected=="original":
                self.assertIsNone(winner)
            else:
                self.assertEqual(winner["o"].data[0,0,0], 0)


class Publication(unittest.TestCase):
    def result(self, old, new, original=None):
        snapshot = selection.report_snapshot
        original = snapshot(original or old)
        return dict(quality=new, actual_bpw=2.75, plan_selection=dict(
            acceptance_policy=guard.ACCEPTANCE, initial_report=snapshot(old),
            candidates=[dict(acceptance=dict(relaxed=True))]),
            repair=dict(previous_id="base", save_mode="replace", comparison=dict(
                policy=guard.ACCEPTANCE, previous=snapshot(old), candidate=snapshot(new), accepted=True,
                original=original, decision=selection.replacement_check(original,snapshot(old),snapshot(new)))))

    def test_repeated_replacements_cannot_spend_the_limit_again(self):
        initial, previous, next_result = quality(), quality(.4007,nmse=.045), quality(.4014,nmse=.04)
        result = self.result(previous,next_result,initial)
        result["same_bpw_comparison"] = dict(passed=True,checked=[],separate=False)
        gate = result["repair"]["comparison"]["decision"]
        self.assertTrue(gate["previous"]["passed"])
        self.assertFalse(gate["original"]["passed"])
        self.assertFalse(selection.replacement_allowed(result,"base"))

    def test_unfiltered_block_requires_held_out_check_after_promotion(self):
        row = dict(full_blocks=1, promoted=True, acceptance=dict(relaxed=False))
        self.assertTrue(guard.needs_initial_report(dict(candidates=[row])))
        row["promoted"] = False
        self.assertFalse(guard.needs_initial_report(dict(candidates=[row])))

    def test_report_protects_prior_and_is_rechecked_before_retirement(self):
        job = SimpleNamespace(key="bounded",state=dict(identity={},acceptance_policy=guard.ACCEPTANCE))
        with TemporaryDirectory() as tmp, patch("heretic.quantization.models",return_value=[]):
            work = Path(tmp).resolve()
            q = quality(.4005,nmse=.045)
            result = self.result(quality(),q)
            self.assertTrue(guard.publish_allowed(result,job,work,separate=False))
            self.assertTrue(selection.replacement_allowed(result,"base"))
            self.assertFalse(selection.replacement_allowed(result,"other"))
            tampered = copy.deepcopy(result)
            tampered["quality"]["layers"][0]["hidden_state_nmse"] = .0499
            self.assertFalse(selection.replacement_allowed(tampered,"base"))
            q["metrics"]["kl_divergence"] = .402
            self.assertLess(guard.rank(q),guard.rank(quality()))
            failed = self.result(quality(),q)
            self.assertFalse(guard.publish_allowed(failed,job,work,separate=False))
            self.assertFalse(selection.replacement_allowed(failed,"base"))
            self.assertTrue(guard.publish_allowed(failed,job,work,separate=True))
            self.assertFalse(selection.replacement_allowed(failed,"base"))
            self.assertTrue((work/"quality-bounded.json").is_file())
