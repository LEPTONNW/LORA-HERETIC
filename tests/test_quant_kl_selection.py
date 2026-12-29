# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic 06 acceptance and the 07 resume boundary. No model or GPU."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase

import numpy as np

from heretic import quant_bench_data as data
from heretic import quant_block as block
from heretic import quant_selection as selection


def _job():
    state = dict(digest="sealed05", tag="fast_q4_k",
                 identity=dict(signature="source", tokenizer="tokenizer"),
                 winner=dict(kl_optimization=dict(parent="fast_q4_k", selected=False)),
                 kl_finished=True, kl_adjacent=dict(complete=True), block_data=dict(mode="high"))
    return NS(state=state, save=state.update, benchmark=(
        dict(SELECTION=[{}, {}, {}], REPORT=[{}]), dict(SELECTION="selection", REPORT="report")))


def _candidate(kl=1., hits=90_000, tail=3., drift=.038):
    n = data.BUDGET - 3
    metrics = dict(positions=n, kl_divergence=kl, top1_matches=hits, kl_p95=tail,
                   kl_max=10., vocabulary=262144, unit="nats", kl_direction="source || gguf",
                   top1_agreement_pct=100*hits/n)
    return dict(selection=dict(input_set=data.VERSION+".SELECTION", input_tokens=data.BUDGET,
                              sequences=3, sequence_length=data.LIMIT, token_ids_sha256="selection",
                              metrics=metrics), layers=[dict(selection_hidden_state_nmse=drift)],
                metrics={"kl_divergence":.001, "top1_matches":120_000})


class StrictSelectionTests(TestCase):
    def test_only_exact_selection_kl_and_hits_matter(self):
        parent = _candidate()
        for candidate, expected in [
                (_candidate(kl=.9999999999, tail=9., drift=.9), True),
                (_candidate(hits=90_001, tail=9., drift=.9), True),
                (_candidate(kl=.2, hits=90_001), True),
                (_candidate(tail=.01, drift=0.), False),
                (_candidate(kl=1.000000001, hits=95_000), False),
                (_candidate(kl=.001, hits=89_999), False)]:
            for report in ({}, {"kl_divergence":8., "top1_matches":0}):
                candidate["metrics"] = report
                decision = selection.kl_selection_check(_job(), parent, candidate)
                self.assertEqual(decision["passed"], expected)
                self.assertEqual(decision["split"], "SELECTION")
                self.assertEqual(decision["parent_sha256"], "sealed05")

    def test_screen_or_report_cannot_substitute_for_full_selection(self):
        for field, value in [("input_set", data.VERSION+".REPORT"),
                             ("token_ids_sha256","report"), ("input_tokens",40_006),
                             ("positions",13_497), ("kl_divergence",float("nan")),
                             ("top1_agreement_pct",99.)]:
            candidate = _candidate(kl=.5)
            row = candidate["selection"]
            (row if field in row else row["metrics"])[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                selection.kl_selection_check(_job(), _candidate(), candidate)

    def test_recheck_stops_before_existing_07_or_published_06(self):
        state = _job().state
        self.assertTrue(selection._recheck_kl(state))
        for extra in [dict(joint_finished=True), dict(kl_finished=False), dict(kl_rechecked=True),
                      dict(blocks=[{}]), dict(plus_progress={"step":10}), dict(joint_input={"g":1}),
                      dict(block_output_checks=[{}]), dict(block_schedule={"steps":42}),
                      dict(archives={"RCO":{}}), dict(archive_pending={"stage":"RCO"}),
                      dict(save_offer={"slot":"a"}), dict(tag="actual_kl")]:
            self.assertFalse(selection._recheck_kl(dict(state, **extra)))
        state["winner"]["kl_optimization"]["final"] = "paired-selection-v1"
        self.assertFalse(selection._recheck_kl(state))


class JointInputTests(TestCase):
    def test_changed_parent_rechecks_depth_zero_and_restarts_lion(self):
        job = _job()
        self.assertFalse(selection._prepare_joint(job))
        job.state.update(block_output_checks=[dict(depth=0)], block_schedule=dict(steps=10),
                         plus_progress=dict(step=3), stream_hash="old")
        original = deepcopy(job.state)
        self.assertFalse(selection._prepare_joint(job))
        self.assertEqual(job.state, original)
        job.state["digest"] = "sealed06"
        self.assertFalse(selection._prepare_joint(job))
        self.assertFalse(job.state["block_output_checks"])
        self.assertIsNone(job.state["plus_progress"])
        self.assertIsNone(job.state["stream_hash"])
        self.assertEqual(job.state["joint_input"]["gguf"], "sealed06")

    def test_old_committed_prefix_remains_sealed(self):
        job = _job()
        job.state.update(blocks=[dict(layer=0)], stream_hash="stream")
        self.assertTrue(selection._prepare_joint(job))
        job.state["digest"] = "other"
        untouched = deepcopy(job.state)
        with self.assertRaises(ValueError):
            selection._prepare_joint(job)
        self.assertEqual(untouched, job.state)

    def test_resume_requires_identical_packed_weights_stream_layer_and_schedule(self):
        job = _job()
        selection._prepare_joint(job)
        q = block.Packed(np.arange(34,dtype=np.uint8).reshape(1,1,34), NS(name="Q8_0"), (1,32), 32)
        packed = {"q":q}
        stamp = block._lion_input(job, 3, packed, 40)
        job.state["plus_progress"] = dict(layer=3, step=2, input_sha256=stamp)
        self.assertTrue(block._resume_lion(job, 3, packed, 40))
        self.assertFalse(block._resume_lion(job, 2, packed, 40))
        self.assertFalse(block._resume_lion(job, 3, packed, 41))
        q.data[0,0,0] += 1
        self.assertFalse(block._resume_lion(job, 3, packed, 40))
        q.data[0,0,0] -= 1
        job.state["stream_hash"] = "new"
        self.assertFalse(block._resume_lion(job, 3, packed, 40))
        self.assertEqual(job.state["plus_progress"]["input_sha256"], stamp)
