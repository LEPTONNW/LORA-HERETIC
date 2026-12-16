# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU-only checks. Never open a calibration set, model or real checkpoint."""
import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_guard as guard, quant_joint as joint, quant_measure as measure
from heretic.quant_search import Search
from heretic.quant_selection import selection_key
from test_iq2_profiles import synthetic_allocator


def quality(kl=.6, tail=3., hits=258, drift=.05):
    m = dict(kl_divergence=kl, kl_p95=tail, top1_matches=hits, positions=336,
             top1_agreement_pct=100*hits/336, vocabulary=262144, unit="nats",
             kl_direction="source || gguf")
    return dict(metrics=m, selection=dict(metrics=m.copy()), schema=2, input_set="report",
                source_dtype="BF16", evaluation="forced", token_ids_sha256="abc",
                layers=[dict(hidden_state_nmse=drift, selection_hidden_state_nmse=drift)])


class RowGuards(unittest.TestCase):
    def setUp(self):
        self.w = torch.ones(5, 2)
        self.w[-1] = 0
        self.fast = self.w + 1
        self.challenger = self.w + torch.tensor([[.5,.5],[0,1.1],[3,.5],[1,1],[.5,.5]])
        self.h, self.z, self.val = torch.ones(2), torch.eye(2), torch.tensor([[0.,1.]])

    def test_both_losses_required_including_after_packing(self):
        raw = torch.arange(20, dtype=torch.uint8).view(10,2)
        module = SimpleNamespace(iq=lambda *args: (self.fast, raw, torch.zeros(4)))
        with patch.dict(sys.modules, iq31=module), patch.object(joint, "_joint",
                return_value=(self.challenger, raw+40, None, 8)) as optimize:
            args = (self.w, self.h, self.z, 2)
            _, data, _, _ = joint.encode(*args, dict(guard=True, fast_reference=True), validation=self.val)
            optimize.assert_not_called()
            self.assertTrue(torch.equal(data,raw))
            out, data, stats, _ = joint.encode(*args, dict(guard=True), validation=self.val)
        self.assertEqual(stats[2:].tolist(),[1,2])
        self.assertTrue(torch.equal(out[1:],self.fast[1:]))
        self.assertTrue(torch.equal(data[2:],raw[2:]))
        self.assertTrue(torch.equal(data[:2],raw[:2]+40))

    def test_joint_block_reverts_entire_rejected_rows(self):
        from heretic.quant_block import NAMES, guard_block_rows
        from safetensors.torch import save_file
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp)/"fixture.safetensors")
            save_file(dict(mlp_out=self.val, mlp_out_ms=self.h), path)
            dense = SimpleNamespace(capture_name=lambda i:path, group=lambda key:"mlp_out")
            iq = SimpleNamespace(SAMPLES=0,imp_x=lambda a,g:(a[g],a[g+"_ms"],self.z))
            def tensor(value):
                return SimpleNamespace(shape=(5,2), kind=SimpleNamespace(name="Q8_0"),
                                       data=np.full((5,1,4), value, dtype=np.uint8))
            old, new = tensor(1), tensor(2)
            with patch.dict(sys.modules, dense31=dense, iq31=iq), patch(
                    "heretic.quant_repair._unpack", side_effect=[self.fast, self.challenger]):
                kept, changed = guard_block_rows(0,{NAMES["down"]:self.w},
                                                dict(down=old),dict(down=new),"cpu")
            self.assertEqual((kept, changed), (dict(down=1), dict(down=2)))
            self.assertTrue((old.data==1).all())
            self.assertEqual(new.data[:,0,0].tolist(), [2,1,1,1,1])


class ScoreGuards(unittest.TestCase):
    def test_rank_and_independent_final_report(self):
        a, b = quality(.6422,3.3391,257), quality(.6443,3.2136,259)
        self.assertLess(selection_key(b,guarded=True), selection_key(a,guarded=True))
        self.assertLess(selection_key(a), selection_key(b))
        previous = guard.rank(b)
        b["metrics"]["kl_p95"] = 99
        self.assertEqual(previous,guard.rank(b))
        self.assertEqual(guard.report_gate(a,b)["regressions"],["kl","p95"])
        for worse, metric in ((quality(kl=.61),"kl"), (quality(tail=4),"p95"),
                              (quality(hits=257),"disagreement"),(quality(drift=.06),"hidden_nmse")):
            self.assertEqual(guard.report_gate(quality(),worse)["regressions"],[metric])

    def test_hq_ignores_unrelated_presets_even_if_their_nmse_is_better(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            path = work/"existing.gguf"
            path.write_bytes(b"same input and bpw")
            identity = dict(signature="s", tokenizer="t", source="output")
            job = SimpleNamespace(state=dict(identity=identity), key="mode")
            old = dict(identity, quality=quality(.39252, 2.30208, 258, .04036),
                       actual_bpw=2.75, target_bpw=2.75, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            result = dict(quality=quality(.33153, 1.89411, 259, .04645), actual_bpw=2.75,
                          target_bpw=2.75, plan_selection={}, plan={"x":"IQ2_S"}, types={"IQ2_S":1})
            for mode in ("fast","balanced","high","high_plus"):
                result["quality_mode"] = mode
                other = [({"id":key},path,dict(old,quality_mode=key))
                         for key in ("fast","balanced","high","high_plus","refine") if key != mode]
                other.append(({"id":"legacy"},path,old))
                with patch("heretic.quantization.models", return_value=other):
                    self.assertTrue(guard.publish_allowed(result,job,work,separate=False))
                    self.assertEqual(result["same_bpw_comparison"]["checked"],[])
                    other.append(({"id":"same"},path,dict(old,quality_mode=mode)))
                    self.assertFalse(guard.publish_allowed(result,job,work,separate=False))
                    self.assertTrue(guard.publish_allowed(result,job,work,separate=True))
                    saved = json.loads((work/"quality-mode.json").read_bytes())
                    self.assertEqual(saved["quality"]["quality_mode"],mode)
                    self.assertEqual(saved["final_plan"],result["plan"])
                    self.assertEqual(saved["quality"]["checked"][0]["regressions"],["hidden_nmse"])
                    self.assertEqual(path.read_bytes(),b"same input and bpw")

    def test_reject_or_save_separately_only_same_bpw_and_source(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            path = work/"old.gguf"
            path.write_bytes(b"existing")
            identity = dict(signature="sig",tokenizer="tok",source="output")
            job = SimpleNamespace(state=dict(identity=identity), key="test")
            old = dict(identity, quality=quality(), actual_bpw=2.74999, target_bpw=2.75,
                       sha256=hashlib.sha256(b"existing").hexdigest())
            new = dict(quality=quality(.59,4.,260), actual_bpw=2.74999,
                       target_bpw=2.75,plan_selection={})
            items = [({"id":str(i)},path,meta) for i,meta in enumerate((
                old,dict(old, signature="other"),dict(old,actual_bpw=2.90,target_bpw=2.90)))]
            with patch("heretic.quantization.models", return_value=items):
                self.assertFalse(guard.publish_allowed(new,job,work,separate=False))
                self.assertEqual(len(new["same_bpw_comparison"]["checked"]),1)
                self.assertTrue(guard.publish_allowed(new,job,work,separate=True))
                self.assertFalse(new["same_bpw_comparison"]["passed"])
                self.assertTrue((work/"quality-test.json").is_file())
                new["quality"] = quality(.59,2.9,260)
                self.assertTrue(guard.publish_allowed(new,job,work,separate=False))
                new["quality"]["token_ids_sha256"] = "other"
                self.assertFalse(guard.publish_allowed(new,job,work,separate=False))
                self.assertTrue(guard.publish_allowed(new,job,work,separate=True))
            self.assertEqual(path.read_bytes(),b"existing")


class MeasurementGuards(unittest.TestCase):
    def test_fast_can_win_and_resume_at_kl_without_reencoding(self):
        self._resume_at_kl(False)

    def test_aligned_kl_resume_rejects_lower_score_with_regression(self):
        with patch.dict("os.environ", HERETIC_GSQ_ALIGNED="1"):
            self._resume_at_kl(True)

    def test_scale_promotes_only_against_the_sealed_joint_candidate(self):
        with patch.dict("os.environ", HERETIC_GSQ_ALIGNED="1"):
            for kl, hits, accepted in ((.45, 258, False), (.43, 257, False),
                                       (.44, 259, False), (.43, 258, True)):
                with self.subTest(kl=kl, hits=hits):
                    self._resume_at_kl(True, (kl, hits, accepted))

    @patch.dict("os.environ", HERETIC_GSQ_ALIGNED="1")
    def test_bounded_resume_accepts_small_scale_kl_loss_and_rechecks_report(self):
        self._resume_at_kl(True, (.4405, 258, True), bounded=True)

    def _resume_at_kl(self, modern, scale_case=None, bounded=False):
        from heretic import quant_resume, quant_selection
        key = "model.language_model.layers.0.self_attn.o_proj.weight"
        layout = dict(plan={key:"IQ3_S"},objective=.1,bytes=4,payload_bpw=2.75)
        rows = [dict(name=key,n=256,layer=0,influence=1,types={
            fmt:dict(nmse=.1,validation=.1) for fmt in measure.IQ})]
        encodings = []
        def solve(profile,target,*,search):
            search["projection_floors"] = {key:"IQ3_S"}
            return dict(initial=layout,best=layout,checkpoint=None,steps=1,objectives=[])
        def write(handle,profile,name,*,tuning,**kw):
            encodings.append((tuning.raw,key in tuning.reencode))
            handle.write(b"fast" if tuning.raw else b"slow")
            return dict(plan=layout["plan"],actual_bpw=2.75,target_bpw=2.75,types={})
        def evaluate(handle,*,label,reference):
            q = quality(kl=.5 if label=="fast_reference" else .6)
            if modern:
                if label != "fast_reference":
                    q = quality(kl=.4, hits=257)
                if label == "block_joint":
                    q = quality(kl=.44)
                if label == "scale_kl":
                    q = quality(kl=scale_case[0], hits=scale_case[1], drift=.045 if bounded else .05)
                if bounded:
                    q.update(source_files=["synthetic"], device="cpu")
                q["by_group"] = {"ko": q["metrics"].copy()}
                q["selection"]["by_group"] = {"ko": q["selection"]["metrics"].copy()}
            q["selection"]["token_ids_sha256"] = "123"
            return q
        with TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            (work/"sensitivity.json").write_text(json.dumps(rows))
            (work/"capture.json").write_text("{}")
            (work/"plan-IQ2_S.json").write_text(json.dumps(dict(
                profile="IQ2_S",target=2.75,bytes=4,rco_steps=1)))
            def joint(handle, **kw):
                if scale_case:
                    handle.seek(0)
                    handle.write(b"join")
                return dict(layers=[dict(accepted=True)] if scale_case else [])

            def refine(parent, scratch, job):
                self.assertTrue(job.state["joint_finished"])
                parent.seek(0)
                self.assertEqual(parent.read(), b"join")
                scratch.write(b"tune")
                return dict(steps=32)

            modules = dict(dense31=SimpleNamespace(work=work,pre="",hdr={"embed_tokens.weight":{"shape":[5,2]}}),
                           quality_data31=SimpleNamespace(GSQ_STEPS=32, REFIT_STEPS=1),
                           allocate31=SimpleNamespace(solve=solve),
                           export31=SimpleNamespace(write_candidate=write,
                               inspect=lambda *args,**kw:layout))
            with (patch.dict(sys.modules,modules), patch.object(quant_resume,"HOME",work),
                  patch("heretic.quant_measure.second_pass",return_value=(
                        rows,measure.schedules(rows,"high"),dict(version=guard.VERSION))),
                  patch("heretic.quant_report.quality_report",side_effect=evaluate),
                  patch("heretic.quantization.current_plan",return_value=True),
                  patch("heretic.quantization.models",return_value=[]),
                  patch("heretic.quant_block.refine_blocks",side_effect=joint),
                  patch("heretic.quant_teacher.required_bytes",return_value=0),
                  patch("heretic.quant_scale.refine_scales",side_effect=refine) as tuning,
                  patch("heretic.quant_kl.refine",side_effect=[KeyboardInterrupt,(None,{},dict(steps=0))])):
                job = quant_resume.Job("a"*32,["--quality","high","output","IQ2_S","test"])
                job.state["quality_policy"] = guard.VERSION
                if bounded:
                    job.state["acceptance_policy"] = guard.ACCEPTANCE
                if scale_case:
                    job.state["scale_kl_recipe"] = "ggml-scale-v1"
                job.bind("output","IQ2_S","test","sig","tok",work,"alloc",None)
                target = job.path("publish.part")
                args = (target,"IQ2_S","test",work)
                with patch.object(quant_resume,"active",job), self.assertRaises(KeyboardInterrupt):
                    quant_selection.choose(*args,quality_mode="high")
                restored = quant_resume.Job(job.key)
                restored.export_context = dict(model="gemma4-31b",quality_mode="high",
                    profile="IQ2_S",source="output",tokenizer="tok",signature="sig")
                with (patch.object(quant_resume,"active",restored),
                      patch("heretic.quant_decision._ask",return_value="no") as ask):
                    result = quant_selection.choose(*args,quality_mode="high")
                if scale_case and not scale_case[2]:
                    ask.assert_called_once()
                    self.assertEqual(ask.call_args.args[0]["stage"], "scale_kl")
                else:
                    ask.assert_not_called()
                self.assertTrue(result["same_bpw_comparison"]["separate"])
                self.assertEqual(result["quality_mode"],"high")
                if scale_case:
                    tuning.assert_called_once()
                    if bounded:
                        self.assertTrue(result["plan_selection"]["candidates"][-1]["acceptance"]["relaxed"])
                        self.assertTrue(result["same_bpw_comparison"]["initial"]["passed"])
                    accepted = scale_case[2]
                    self.assertEqual(result["scale_refinement"]["selected"], accepted)
                    self.assertEqual(target.read_bytes(), b"tune" if accepted else b"join")
                    self.assertEqual(result["plan_selection"]["selected"], "scale_kl" if accepted else "block_joint")
                    return
                tuning.assert_not_called()
                self.assertEqual(result["plan_selection"]["selected"],"fast_reference")
                self.assertEqual(result["projection_floors"],{key:"IQ3_S"})
                self.assertEqual(target.read_bytes(),b"fast")
                self.assertEqual(encodings,[(True,False),(False,True)])
                if modern:
                    rows = result["plan_selection"]["candidates"]
                    self.assertTrue(rows[0]["promoted"])
                    self.assertFalse(rows[1]["promoted"])
                    self.assertEqual(rows[1]["regressions"], ["disagreement"])
                    self.assertIn("ko", rows[1]["report_by_group"])
                    self.assertIn("ko", rows[1]["by_group"])

    def test_matrix_native_columns_preserved_and_guarded_columns_remeasured(self):
        kinds = [SimpleNamespace(name=k) for k in (*measure.IQ,"Q4_0")]
        w = torch.ones(4,2)
        iq = SimpleNamespace(types=kinds,SAMPLES=2,SAMPLES_PER_WINDOW=1,
                             sample_w=lambda k,n:w,unpack_check=lambda *args:None)
        row = dict(name="test",rows=4,influence=1,train_batches=[[1.,1.] for _ in kinds],
                   types={k.name:dict(validation=1.,nmse=1.) for k in kinds})
        policies = measure.schedules([row],"high")
        x = torch.cat([torch.eye(2),torch.eye(2)])
        def encode(tile,h,z,bits,policy,*,validation):
            self.assertTrue(torch.equal(validation,x[2:]))
            self.assertEqual(policy, dict(policies[f"IQ{bits}_S"]["test"],expired=None))
            return tile+.25,None,[0,0,2],8
        with patch.object(joint,"encode",side_effect=encode) as call, patch("torch.cuda.manual_seed"):
            updated = measure._matrix(iq,row,(x,torch.ones(2),x[:2]),policies)
        self.assertEqual(call.call_count,2)
        self.assertEqual(updated["types"]["Q4_0"],row["types"]["Q4_0"])
        self.assertEqual(updated["train_batches"][2],row["train_batches"][2])
        for fmt in measure.IQ:
            self.assertEqual(updated["types"][fmt]["accepted_rows"],2)
            self.assertAlmostEqual(updated["types"][fmt]["nmse"],.0625)
            self.assertEqual(row["types"][fmt]["nmse"],1.)

    def test_layer_resume_and_frozen_encoder_policies(self):
        rows = [dict(layer=i,name=str(i),rows=4, influence=1,types={
            fmt:dict(validation=.1,nmse=.2) for fmt in measure.IQ}) for i in (0,1)]
        def batch(items, policies):
            data = copy.deepcopy(items)
            for item in data:
                for fmt in measure.IQ:
                    item["types"][fmt]["accepted_rows"] = 1
            return data
        with TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            path = work/"sensitivity.json"
            original = json.dumps(rows)
            path.write_text(original)
            with patch.object(measure,"_run_layer",side_effect=[batch(rows[:1],{}),KeyboardInterrupt]):
                with self.assertRaises(KeyboardInterrupt):
                    measure.second_pass(work,rows,"high")
            with patch.object(measure,"_run_layer",side_effect=batch) as run:
                new, policies, info = measure.second_pass(work,rows,"high")
                self.assertEqual((run.call_count,info["accepted_rows"],info["fast_rows"]),(1,4,12))
                self.assertEqual(measure.second_pass(work,rows,"high")[0],new)
                self.assertEqual(run.call_count,1)
                measure.second_pass(work,rows,"balanced")
                self.assertEqual(run.call_count,3)
            self.assertEqual(path.read_text(),original)
            search = Search("high",0,new,{},None)
            search.policies = policies
            for fmt in measure.IQ:
                self.assertEqual(search.policy("0",fmt), dict(policies[fmt]["0"],
                                 expired=None,fast_reference=False))

    def test_same_byte_budget_for_all_candidates_and_replay(self):
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            rows = json.loads((Path(tmp)/"sensitivity.json").read_bytes())
            plan = dict(profile="IQ2_S", target=2.75)
            groups = {r["name"]:"mlp" if ".mlp." in r["name"] else "attn" for r in rows}
            plain = solve(plan["profile"],plan["target"])
            for mode in ("high","balanced"):
                search = Search(mode,0,rows,plan,solve,clock=lambda:0)
                search.config = dict(search.config,iterations=1,proposals=0)
                search.policies = measure.schedules(rows,mode)
                search.groups = groups
                stages = []
                for stage, candidate in search.propose():
                    stages.append(stage)
                    self.assertEqual(search.raw,stage=="fast_reference")
                    self.assertEqual(candidate["bytes"],plain["bytes"])
                    self.assertTrue(0 <= 2.75-candidate["payload_bpw"] < .001)
                    for suffix in guard.PROJECTIONS:
                        self.assertTrue(any(k.endswith(suffix) for k in search.floors))
                    for k in search.floors:
                        self.assertNotEqual(candidate["plan"][k],"IQ2_S")
                self.assertEqual(stages[:2],["fast_reference","joint_gsq"])
                replay = Search(mode,0,rows,plan,None,clock=lambda:0)
                replay.policies, replay.groups = search.policies, groups
                replay.solutions = json.loads(json.dumps(search.solutions))
                self.assertEqual(next(replay.propose())[0],"fast_reference")
                self.assertEqual(replay.floors,search.floors)

    def test_manual_target_native_byte_reachability(self):
        # Upgrading both sensitive matrices costs 7. Only 3 + 5 reaches 8.
        rows = [dict(name=str(i)+suffix,n=128,influence=1,types={
            "low":dict(validation=1,nmse=1),"high":dict(validation=0,nmse=0)})
            for i,suffix in enumerate((*guard.PROJECTIONS,"other"))]
        cost = np.array([[10,13],[10,14],[10,15]])
        result = guard.precision_floors(rows,["low","high"],cost,np.ones_like(cost,bool),38)
        self.assertEqual(result,{rows[0]["name"]:"high"})
