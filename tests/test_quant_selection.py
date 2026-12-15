# SPDX-License-Identifier: AGPL-3.0-or-later
"""No model, GPU, external dataset or network required."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from heretic.quant_selection import comparable, improved, replacement_allowed, selection_key, summary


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

    def test_comparable_candidate_can_be_saved_separately_but_never_authorizes_removal(self):
        old = quality(.39252, 87)
        lower_kl = quality(.33782, 86)
        self.assertTrue(comparable(old, lower_kl))
        self.assertFalse(improved(old, lower_kl))
        self.assertFalse(comparable(old, {**lower_kl, "token_ids_sha256":"other"}))
        self.assertFalse(comparable(old, quality(float("nan"))))
        better = quality(.30, 90)
        gate = dict(previous=summary(old), candidate=summary(better), accepted=True)
        result = dict(quality=better, repair=dict(previous_id="A", save_mode="separate", comparison=gate))
        self.assertFalse(replacement_allowed(result, "A"))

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
        self.assertEqual((data.TRAIN_WINDOWS,data.SAMPLES),(64,4096))
        with patch.object(data,"_esc_can_segment",side_effect=AssertionError("Unexpected dialogue")):
            fixed = {}
            base = data.calibration(tokenizer,False,fixed_samples=fixed)
            self.assertEqual(len(base),64)
            self.assertFalse(fixed)
            validation = data.calibration(tokenizer,True)
        with patch.dict(os.environ,HERETIC_GSQ_LEGACY_65="1"):
            data = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(data)
        self.assertEqual((data.TRAIN_WINDOWS,data.SAMPLES),(65,4160))
        for dev,count in ((True,data.DEV_WINDOWS),(False,data.TRAIN_WINDOWS)):
            fixed = {}
            windows = data.calibration(tokenizer,dev,fixed_samples=fixed)
            self.assertEqual(len(windows),count)
            self.assertEqual(validation if dev else base,windows if dev else windows[:-1])
            self.assertEqual(set(fixed),set() if dev else {data.BASE_TRAIN_WINDOWS})
            for ids,segments,pos in windows:
                self.assertEqual((len(ids),len(segments),len(pos)),(data.LENGTH,)*3)
                self.assertEqual(pos[0],0)
                self.assertTrue(all(pos[i]==(pos[i-1]+1 if segments[i-1]==segments[i] else 0)
                                    for i in range(1,len(ids))))
            if dev:
                continue
            ids,segments,_ = windows[data.BASE_TRAIN_WINDOWS]
            dialogue = "".join(chr(v) for v,part in zip(ids,segments) if part == 0)
            self.assertEqual(dialogue.count("<bos>"),1)
            self.assertEqual(dialogue.count("<|turn>user\n"),4)
            self.assertTrue(dialogue.endswith("<turn|>\n"))
            selected = fixed[data.BASE_TRAIN_WINDOWS]
            self.assertEqual(len(set(selected)),64)
            self.assertEqual(len(selected),64)
            cursor = 0
            for prompt,answer in data.ESC_CAN_DIALOGUE:
                self.assertNotIn(prompt,prompts)
                cursor = dialogue.index(prompt,cursor) + len(prompt)
                start = dialogue.index(answer,cursor)
                cursor = start + len(answer)
                self.assertEqual(sum(start <= p+1 < cursor for p in selected),16)
