# SPDX-License-Identifier: AGPL-3.0-or-later
"""No model, GPU, external dataset or network required."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

from heretic.quant_selection import improved, replacement_allowed, selection_key, summary


def quality(kl=1.,hits=70):
    return dict(schema=2,source_files=["weights"],source_dtype="BF16",evaluation="answer",
                input_set="report",token_ids_sha256="same",device="cuda:0",
                metrics=dict(kl_divergence=kl,top1_matches=hits,top1_agreement_pct=float(hits),
                             positions=100,vocabulary=262144,kl_direction="source || gguf",unit="nats"))


class SelectionTests(TestCase):
    def test_guard_requires_no_regression_and_one_gain(self):
        self.assertTrue(improved(quality(),quality(.9)))
        self.assertTrue(improved(quality(),quality(1.,71)))
        for score in (quality(),quality(1.01,90),quality(.1,69),quality(float("nan")),
                      quality(-1),quality(1.-1e-8),quality(.5,101)):
            self.assertFalse(improved(quality(),score))

    def test_changed_inputs_or_unrelated_pair_cannot_authorize_removal(self):
        old,new = quality(),quality(.8,74)
        for key in ("input_set","token_ids_sha256","source_files","schema","device"):
            self.assertFalse(improved(old,{**new,key:"other"}))
        gate = dict(previous=summary(old),candidate=summary(new),accepted=True)
        result = dict(quality=new,repair=dict(previous_id="A",comparison=gate))
        self.assertTrue(replacement_allowed(result,"A"))
        self.assertFalse(replacement_allowed(result,"B"))
        result["quality"] = quality(1.1,75)
        self.assertFalse(replacement_allowed(result,"A"))

    def test_final_scores_are_ignored_for_plan_selection(self):
        def option(dev,final):
            return dict(selection=quality(dev),metrics=quality(final)["metrics"],
                        layers=[dict(selection_hidden_state_nmse=.1)])
        self.assertLess(selection_key(option(.4,1.)),selection_key(option(.5,.1)))
        self.assertEqual(selection_key(option(.4,.2)),selection_key(option(.4,7.)))

    def test_answer_spans_and_window_boundaries(self):
        path = Path(__file__).resolve().parents[1]/"양자화도구"/"gsq31"/"quality_data31.py"
        spec = importlib.util.spec_from_file_location("quality_data31",path)
        data = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(data)
        tokenizer = SimpleNamespace(encode=lambda s,**kwargs:SimpleNamespace(ids=list(map(ord,s))))
        prompts = set()
        for _,prompt,answer in (*data.SELECTION,*data.REPORT):
            self.assertNotIn(prompt,prompts)
            prompts.add(prompt)
            ids,span = data.conversation(tokenizer,prompt,answer)
            self.assertEqual("".join(chr(ids[i+1]) for i in span),answer)
        for dev,count in ((True,data.DEV_WINDOWS),(False,data.TRAIN_WINDOWS)):
            windows = data.calibration(tokenizer,dev)
            self.assertEqual(len(windows),count)
            for ids,segments,pos in windows:
                self.assertEqual((len(ids),len(segments),len(pos)),(data.LENGTH,)*3)
                self.assertEqual(pos[0],0)
                self.assertTrue(all(pos[i]==(pos[i-1]+1 if segments[i-1]==segments[i] else 0)
                                    for i in range(1,len(ids))))
