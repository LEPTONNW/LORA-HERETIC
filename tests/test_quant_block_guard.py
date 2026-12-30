# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage 07 regression tests using small synthetic packed weights only."""
import io
import json
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_block as block, quant_block_guard as guard
from heretic import quant_high as high, quant_selection as selection
from heretic.quant_codes import read_ids
from heretic.quant_high_output import OutputKL


def score(depth, kl=.5, hits=90, *, late_kl=.7, late_hits=12):
    return dict(depth=depth, kl=kl, hits=hits, top1=float(hits), positions=100, sequences=10,
                long_context_8192_plus=dict(kl=late_kl,hits=late_hits,top1=5*late_hits,
                                            positions=20,sequences=4))


class RowChecks(TestCase):
    def test_two_scale_updates_use_frozen_weights_and_separate_optimizer(self):
        base = {"q":torch.ones(2,3,requires_grad=True)}
        scale = {"q":torch.ones(2,1)}
        plan = NS(budget=high.Schedule(80,8))
        public = NS(plan=plan,output=NS(due=lambda *_:False))
        samples = [torch.ones(1,8,3) for _ in range(6)]
        targets = [(x*2,x*2) for x in samples]
        def forward(_,x,weights,gains,*args):
            self.assertFalse(weights["q"].requires_grad)
            y = x * (weights["q"] * gains["q"]).mean()
            return y,y
        with (patch.object(block,"forward",forward),patch.object(block,"lion_step",
                wraps=block.lion_step) as update,patch.object(block.CodeSearch,"draw",
                side_effect=AssertionError("no Gumbel draws during scale-only pass"))):
            block.fit_scales(None,0,base,scale,samples,targets,[()]*6,public,torch.device("cpu"),1,False)
        self.assertEqual(update.call_count,2)
        self.assertIsNone(base["q"].grad)
        self.assertTrue((base["q"]==1).all())
        torch.testing.assert_close(scale["q"],torch.full((2,1),1.00375))

    def test_final_selection_rejects_lost_long_context_hit_or_kl_tie(self):
        def split(kl, late_hits=8):
            return dict(token_ids_sha256="same",sequences=2,
                        metrics=dict(kl_divergence=kl,top1_matches=80,top1_agreement_pct=80.,positions=100),
                        long_context_8192_plus=dict(kl_divergence=.4,top1_matches=late_hits,
                                                    top1_agreement_pct=10.*late_hits,positions=10))
        self.assertTrue(guard.selection_passes(split(1),split(.9)))
        self.assertFalse(guard.selection_passes(split(1),split(.9,7)))
        self.assertFalse(guard.selection_passes(split(1),split(1,9)))
        with self.assertRaises(ValueError):
            guard.selection_passes(split(1),dict(split(.9),token_ids_sha256="different"))

    def test_whole_rows_and_exact_cap(self):
        self.assertEqual(guard.rules()["code_limit_pct"],2)
        self.assertEqual(guard.rules()["tail_limit_pct"],2)
        for cap in (guard.CODE_LIMIT, 0):
            old = np.zeros((100,1,32), dtype="u1")
            new = old.copy()
            new[:75] = 10
            new[80,0,0] = 1
            costs = np.array([32]*75+[0]*25)
            dropped = guard.trim_rows(old,new,costs,np.arange(100),cap*32)
            self.assertEqual(dropped, 75-cap)
            self.assertEqual(costs.sum(),cap*32)
            self.assertTrue((new[:75-cap]==0).all())
            self.assertTrue((new[75-cap:75]==10).all())
            self.assertEqual(new[80,0,0],1)
            self.assertFalse(old.any())

    def test_exact_scale_patch_excludes_code_and_sign_bits(self):
        rng = np.random.default_rng(21)
        for name, size, width in (("IQ1_M",56,256),("Q4_K",144,256),("Q2_K",84,256),
                                  ("IQ3_S",110,256),("Q6_K",210,256),("Q8_0",34,32)):
            raw = rng.integers(0,256,(4,2,size),dtype=np.uint8)
            p = block.Packed(raw,NS(name=name),(4,2*width),width)
            q = block.Packed(raw ^ 255,p.kind,p.shape,width)
            result = guard.scale_candidate({"o":p},{"o":q})["o"]
            np.testing.assert_array_equal(guard.scale_bytes(q), guard.scale_bytes(result))
            np.testing.assert_array_equal(read_ids(result.data.reshape(-1,size),name),
                                          read_ids(raw.reshape(-1,size),name))
            guard.set_scales(result,guard.scale_bytes(p))
            np.testing.assert_array_equal(result.data,raw)

    def test_42_only_independently_validated_scales_survive(self):
        raw = np.zeros((2,1,34),dtype="u1")
        raw[...,:2].view("<f2")[:] = .125
        orig = block.Packed(raw,NS(name="Q8_0"),(2,32),32)
        unsafe = orig.scaled(torch.tensor([[1.01],[1.01]]))
        unsafe.data[...,2:] = 1
        def guarded(i,state,base,candidate,device,**kw):
            if "cap" in kw:
                candidate["q"].data[:] = raw
                return {"q":0},{"q":0}
            candidate["q"].data[0] = raw[0]
            return {"q":1},{"q":0}
        scales = {}
        with patch.object(block,"guard_block_rows",guarded):
            payload, score_value, delta, info = block.compare_block(
                42,{},{"q":orig},{"q":unsafe},"cpu",.11621,.10311,{"q":48},
                lambda _: .11105,cap=2,scales=scales)
        self.assertEqual((score_value,delta,info["selected"]),(.11105,{"q":0},"scale_only"))
        self.assertTrue((payload["q"].data[...,2:] == 0).all())
        np.testing.assert_array_equal(payload["q"].data[0],raw[0])
        self.assertTrue(scales)

    def test_middle_uses_extra_raw_anchors(self):
        budget = high.Schedule(4000)
        obj = OutputKL(NS(plan=NS(budget=budget)),NS(num_hidden_layers=60,
                        final_logit_softcapping=None),None,None,None)
        self.assertFalse(obj.due(29,21))
        self.assertTrue(obj.due(30,21))
        self.assertTrue(obj.due(59,51))
        self.assertEqual(len(obj.anchors),40)
        for k,page in zip(budget.kl_steps(middle=True),budget.anchors(middle=True),strict=True):
            start,count,offset,lengths = budget.cohort(k)
            self.assertEqual(lengths[0],1024)
            self.assertEqual(start+sum(map(sum, high.CYCLE[:k%20])),page)


class SegmentChecks(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        folder = Path(root.name).resolve()
        state = dict(digest="06",tag="actual_kl",slot="a",block_recipe=high.RECIPE,
                     identity=dict(signature="bf16",tokenizer="test"))
        self.job = NS(state=state,save=state.update,path=lambda name:folder/name,other=lambda:"b")
        self.orig = np.zeros((2,1,34),dtype="u1")
        self.orig[...,:2].view("<f2")[:] = .125
        self.parent = io.BytesIO(self.orig.tobytes())
        kind = type("Kind",(),{"name":"Q8_0"})
        p = block.Packed(self.orig,kind,(2,32),32)
        self.scale = p.scaled(torch.full((2,1),1.025))
        self.live = self.orig.copy()
        self.live[...,2:] = 7
        t = NS(data=self.live,tensor_type=kind,n_elements=64,data_offset=0)
        self.reader = NS(names={"q":"q"},tensors={"q":t})
        dense = NS(paths=lambda i:{block.NAMES["q"]:"q"},gguf=NS(GGML_QUANT_SIZES={kind:(32,34)}))
        stub = patch.dict(sys.modules,dense31=dense)
        stub.start()
        self.addCleanup(stub.stop)
        self.rows = [dict(layer=0,projections=["q"],accepted=True,best_step=8,
                          before_nmse=.3,after_nmse=.1,code_search=dict(changed_codes=64),
                          scale_patch=guard.save_scales(self.job,0,{"q":self.scale}),
                          block_comparison=dict(selected="rows",scale_only=.2,scale_rows={"q":2},
                                                scale_step=2))]
        self.out = NS(prefix=lambda stream,depth:42,
                      advance=lambda stream,x,a,b:(x,self.live.tobytes()))
        self.stream = NS(public=NS(output=self.out),student="rejected")

    def run_check(self, scores):
        it = iter(scores)
        self.out.validate = lambda *a: next(it)
        return guard.validate_layer(self.job,self.parent,self.reader,self.stream,self.rows,
                                    score(0),42,self.job.state.get("joint_retry"))

    def test_lower_kl_lost_hit_rolls_back_and_retries_scale(self):
        check = self.run_check([score(1,.4,89),score(1,.48,91)])
        self.assertEqual(check["decision"],"scale_only")
        np.testing.assert_array_equal(self.live,self.scale.data)
        self.assertEqual(self.stream.student,(42,self.scale.data.tobytes()))
        self.assertEqual(self.rows[0]["code_search"]["changed_codes"],0)
        self.assertEqual(self.rows[0]["best_step"],2)

    def test_raw_two_step_scales_survive_but_only_guarded_rows_are_restored(self):
        from safetensors.torch import load_file
        kind = self.scale.kind
        parent = block.Packed(self.orig.copy(),kind,(2,32),32)
        filtered = block.Packed(self.scale.data.copy(),kind,(2,32),32)
        filtered.data[0] = self.orig[0]
        raw = guard.scale_bytes(self.scale)
        patch = guard.save_scales(self.job,1,{"q":filtered},raw={"q":raw},original={"q":parent})
        saved = load_file(str(self.job.path(patch["file"])))
        np.testing.assert_array_equal(saved["q"].numpy(),raw)
        self.assertEqual(saved["q.keep"].tolist(),[False,True])
        guard.load_scales(self.job,1,patch,{"q":parent})
        np.testing.assert_array_equal(parent.data,filtered.data)

    def test_strict_kl_and_long_gate(self):
        self.assertFalse(guard.accepts(score(0),score(1,.5,94)))
        self.assertTrue(guard.accepts(score(0),score(1,.49,90)))
        self.assertFalse(guard.accepts(score(0),score(1,.49,91,late_kl=.70001)))
        self.assertFalse(guard.accepts(score(0),score(1,.49,91,late_hits=11)))
        check = self.run_check([score(1,.4,91,late_hits=11),score(1,.41,91,late_kl=.71),score(1)])
        self.assertEqual(check["decision"],"rollback")
        np.testing.assert_array_equal(self.live,self.orig)
        self.assertEqual(self.parent.getvalue(),self.orig.tobytes())
        path = guard.index_scales(self.job,self.reader,self.rows)
        self.assertEqual(json.loads(Path(path).read_bytes())["parent_sha256"],"06")

    def test_stop_during_retry_replays_from_parent_on_resume(self):
        with self.assertRaises(StopIteration):
            self.run_check([score(1,.6,95)])
        self.assertTrue(self.job.state.get("joint_retry"))
        self.live[:]=201  # simulate an interrupted mmap write
        check = self.run_check([score(1,.49,89),score(1)])
        self.assertEqual(check["decision"],"rollback")
        self.assertEqual(len(check["attempts"]),2)
        self.assertFalse(self.rows[0]["accepted"])
        np.testing.assert_array_equal(self.live,self.orig)
        self.assertEqual(self.stream.student,(42,self.orig.tobytes()))

    def test_fail_closed_on_drift_or_corrupted_patch(self):
        with self.assertRaises(ValueError):
            guard.accepts(score(0),dict(score(1),positions=99))
        with self.assertRaises(ValueError):
            guard.accepts(score(0),score(1,float("nan")))
        with self.assertRaisesRegex(ValueError,"Restored GGUF"):
            self.run_check([score(1,.52),score(1,.51),score(1,.500001)])
        self.rows[0]["scale_patch"]["sha256"] = "damaged"
        with self.assertRaisesRegex(ValueError,"checkpoint changed"):
            self.run_check([])

    def test_legacy_07_restarts_once_preserving_prior_bytes(self):
        job = self.job
        job.state.update(blocks=self.rows,block_output_checks=[score(0)],kl_finished=True,
                         plus_progress={"step":23},stream_hash="stream")
        job.path("a.part").write_bytes(b"parent")
        job.path("b.part").write_bytes(b"previous")
        self.assertFalse(selection._prepare_joint(job))
        self.assertEqual(job.path("previous-07.part").read_bytes(), b"previous")
        self.assertEqual(job.path("a.part").read_bytes(), b"parent")
        self.assertEqual(json.loads(job.path("previous-07.json").read_bytes())["blocks"],self.rows)
        self.assertTrue(job.state["kl_finished"])
        self.assertFalse(job.state["blocks"])
        self.assertIsNone(job.state["plus_progress"])
        job.state.update(blocks=deepcopy(self.rows))
        self.assertTrue(selection._prepare_joint(job))
        job.state["digest"] = "another"
        with self.assertRaises(ValueError):
            selection._prepare_joint(job)

    def test_previous_guard_isolated_from_two_percent_job(self):
        job = self.job
        job.state.update(joint_guard={"version":"guarded-output-segments-v1"},
                         blocks=self.rows,block_output_checks=[score(0)],
                         joint_retry={"end":1},stream_hash="previous")
        job.path("previous-07.part").write_bytes(b"older")
        job.path("b.part").write_bytes(b"5-percent")
        self.assertFalse(selection._prepare_joint(job))
        self.assertIsNone(job.state["joint_retry"])
        self.assertEqual(job.state["joint_guard"]["code_limit_pct"],2)
        self.assertEqual(job.path("previous-07-v1.part").read_bytes(),b"5-percent")
        self.assertEqual(job.path("previous-07.part").read_bytes(),b"older")
