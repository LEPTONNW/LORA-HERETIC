# SPDX-License-Identifier: AGPL-3.0-or-later
"""Mixed refinement schedules, held-out gates and interrupted controller recovery."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_resume, qwen4_refine as wf
from heretic import qwen4_refine_data as data, qwen4_refine_policy as policy
from heretic import qwen4_refine_eval as scoring
from heretic.qwen4_refine_graph import rank_loss
from heretic.qwen4_refine_weights import Shape
from heretic.quant_plus_mix import schedule


def point(x, hits=84):
    return dict(kl_divergence=x,kl_p95=2*x,top1_matches=hits,
                top1_agreement_pct=float(hits),positions=100)


def control(x, late=.52):
    return dict(metrics=point(x),long_context_8192_plus=point(late),sequences=10)


def full(x,late=.52):
    result = control(x)
    ext = dict(sequences=16,token_ids_sha256="same",long_context_8192_plus=point(late))
    return dict(selection=dict(**result,expanded_long=ext,token_ids_sha256="ok"),
                expanded_long=ext,metrics=point(x),layers=[dict(hidden_state_nmse=.03)],
                harmless_alpaca=point(x))


class Rules(TestCase):
    def test_long_tape_releases_only_reloadable_pages(self):
        g = MockGraph()
        g.shape=Shape(40,256,2048,512)
        g.rt.config.hc_count=4
        g.cache_limit=40
        g.cache=dict.fromkeys(range(40))
        with patch("heretic.quant_sampling.host_room",return_value=5<<30):
            policy.reserve_host(g,1024)
            self.assertEqual(g.cache_limit,40)
            policy.reserve_host(g,16384)
            self.assertEqual(g.cache_limit,1)
            self.assertEqual(g.cache,{})

    def test_full_schedule_every_token_once(self):
        rows = np.broadcast_to(np.arange(500)[:,None],(500,1024))
        order = schedule(16000)
        for i in range(0,len(order),500):
            labels = order[i:i+500]
            seq = torch.from_numpy(data.pack(rows,labels,-1))
            self.assertEqual(sorted(seq[:,0].tolist()),list(range(500)))
            self.assertEqual(seq[:16,0].tolist(),list(range(16)))
            start = 0
            counts = {}
            while start<len(seq):
                batch,start = data.group_at(seq,start,9)
                n = batch.shape[1]//1024
                counts[n] = counts.get(n,0)+len(batch)
                for ids in batch[:,::1024].tolist():
                    self.assertEqual(len(set(labels[k] for k in ids)),1)
            self.assertEqual(counts,dict(data.SHAPE))
            self.assertEqual(int((seq[:,-1]==-1).sum()),500-sum(counts.values()))
        with self.assertRaises(ValueError):
            data.group_at(seq,125,16)

    def test_rank_gradient_and_no_change_at_teacher(self):
        teacher = torch.tensor([[2.,1.9,1.,.4,.3,-torch.inf]])
        self.assertEqual(rank_loss(teacher,teacher).item(),0.)
        rival = torch.tensor([[1.9,2.,.5,.4,2.2,-torch.inf]],requires_grad=True)
        grad, = torch.autograd.grad(rank_loss(teacher,rival),rival)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertLess(grad[0,0],0)
        self.assertGreater(grad[0,1],0)
        self.assertGreater(grad[0,4],0)

    def test_selective_and_bounded(self):
        base = torch.ones(2,3,6)
        saved = {k:base.clone() for k in policy.SLOTS}
        for k in policy.SLOTS:
            saved[k][...,0] = 1e-4
            saved[k][...,2] = 100.
        saved["length16"][...,1].neg_()
        saved.update(current=base,moment=torch.zeros_like(base),
                     proposal_moment=torch.zeros_like(base))
        for i in range(32):
            prev = saved["current"]
            new,stats = policy.propose(saved,i,32,1.)
            self.assertTrue(torch.equal(new[...,:2],base[...,:2]))
            if i==0:
                self.assertGreater(float(new[0,0,2]),float(new[0,0,3]))
                self.assertLess(float(new[0,0,3]),1.)
            product = new[:,1]*new[:,2]
            self.assertLessEqual(float(product.log().abs().max()),policy.PAIR_LIMIT+1e-6)
            self.assertLessEqual(float((product/(prev[:,1]*prev[:,2])).log().abs().max()),
                                 stats["lr"]+1e-6)
            saved["current"] = new
        self.assertLess(stats["lr"],policy.INITIAL_LR)

    def test_expanded_long_veto_and_reporting_isolation(self):
        p = full(.45)
        q = full(.44)
        q["metrics"]=point(2,20)
        q["selection"]["long_context_8192_plus"]=point(.99)
        self.assertTrue(policy.check_full(p,q))
        self.assertFalse(policy.check_full(p,full(.3,.53)))
        q["selection"]["expanded_long"]["token_ids_sha256"]="bad"
        with self.assertRaises(ValueError):
            policy.check_full(p,q)

    def test_pooled_late_metrics_do_not_average_percentages(self):
        rec = {"selection":{}}
        layout = SimpleNamespace(report=torch.tensor([False,True]),late=torch.ones(2,dtype=torch.bool))
        ext = SimpleNamespace(report=torch.tensor([False,False,True,True]),late=torch.ones(4,dtype=torch.bool))
        def vector(a):
            x = torch.tensor(a)
            return x,x<.4,x,100
        scoring._extended(rec,layout,vector([.25,.5]),dict(SELECTION=[1],REPORT=[2]),ext,
                          vector([.25,.75,.5,.75]),dict(long_per_split=16,digests=dict(SELECTION="a",REPORT="b")))
        self.assertEqual(rec["selection"]["expanded_long"]["long_context_8192_plus"]["top1_matches"],2)
        self.assertEqual(rec["expanded_long"]["long_context_8192_plus"]["top1_matches"],0)
        self.assertAlmostEqual(rec["selection"]["expanded_long"]["long_context_8192_plus"]["kl_divergence"],1.25/3)


class MockGraph:
    def __init__(self):
        self.shape=Shape(1,4,16,16)
        self.device=torch.device("cpu")
        self.rt=SimpleNamespace(config=SimpleNamespace(hc_count=1))
        self.experts=self
        self.tokens=0
        self.touched=[]
        self.interrupt=False

    def gradient(self,ids,slot,gains,total):
        if self.interrupt and ids.shape[-1]==8192:
            self.interrupt=False
            raise KeyboardInterrupt
        self.tokens+=ids.numel()
        self.touched.append(slot)
        return .1*ids.numel()/total, torch.full_like(gains,ids.numel()/total)

    def release_cache(self):
        pass

    def verify(self,slot,seals):
        assert seals[0]["sha256"]==slot


class Controller(TestCase):
    def setUp(self):
        self.home=Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(quant_resume,"HOME",self.home))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(wf,"_capacity",return_value=16))
        self.enterContext(patch.object(data,"controls"))
        self.graph=MockGraph()
        self.key="a"*32
        self.job=quant_resume.Job(self.key,["--quality","refine","previous","receipt","name"])
        self.job.bind("output/model","NVFP4","test","bf16","hash",self.job.folder,"test","parent")
        self.job.save(kl_calibration=dict(recipe=data.RECIPE))
        self.enterContext(patch.object(wf,"_calibration",return_value=torch.zeros(1,dtype=torch.long).expand(32,500,1024)))
        def hessian(graph,state,*args):
            protected=state["best_slot"] or state.get("unaccepted",{}).get("slot")
            target="b" if protected=="a" else "a"
            state.update(slot=target,probe=dict(slot=target,seals=[dict(sha256=target)]))
        self.enterContext(patch.object(wf,"_hessian",side_effect=hessian))

    def run_job(self,n=8):
        return wf._optimize(self.graph,quant_resume.Job(self.key),self.home,"hash",n)

    def test_mid_step_control_and_full_fallback_resume(self):
        self.graph.interrupt=True
        with (patch.object(scoring,"step_check",side_effect=[control(1),KeyboardInterrupt,
                control(.9),control(.95),control(.85),control(.8),control(.93),control(.84),
                control(.83),control(.82)]),
              patch.object(scoring,"evaluate",side_effect=[full(1),full(.9,.6),KeyboardInterrupt,
                full(.85),full(.8)]) as final):
            with self.assertRaises(KeyboardInterrupt):
                self.run_job()
            saved=quant_resume.Job(self.key).state["w4a16"]
            self.assertEqual(saved["row"],244)
            with self.assertRaises(KeyboardInterrupt):
                self.run_job()
            self.assertEqual(quant_resume.Job(self.key).state["w4a16"]["row"],500)
            with self.assertRaises(KeyboardInterrupt):
                self.run_job()
            self.assertEqual(quant_resume.Job(self.key).state["w4a16"]["attempted"],[4])
            state,gains=self.run_job()
            self.assertEqual(self.graph.tokens,4096000)
            self.assertEqual(state["checks"][2]["parent"],1)
            self.assertLess(state["updates"][2]["lr"],state["updates"][1]["lr"]*.5)
            self.assertEqual(state["checks"][4]["parent"],3)
            self.assertEqual(state["checks"][5]["slot"],None)
            self.assertEqual(state["full_step"],8)
            self.assertEqual(state["best_slot"],None)
            self.assertTrue(torch.equal(self.run_job()[1],gains))
            self.assertEqual(final.call_count,5)

    def test_all_rejected_keep_baseline_and_export_separately(self):
        with (patch.object(scoring,"step_check",side_effect=[control(.5)]+[control(.51)]*8),
              patch.object(scoring,"evaluate",side_effect=[full(1),full(.9),full(.85)])):
            state,gains=self.run_job()
            self.assertEqual(state["best_tag"],"baseline")
            self.assertEqual(state["unaccepted"]["slot"],"a")
            self.assertTrue((gains<1.).any())
            self.assertTrue(all(e["parent"]==0 for e in state["checks"]))
            self.assertTrue(torch.equal(self.run_job()[1],gains))

    def test_all_four_modes_resume_after_last_gradient(self):
        for n in (8,16,24,32):
            self.key=str(n).zfill(32)
            job=quant_resume.Job(self.key,["--quality","refine","previous","receipt","name"])
            job.bind("output/model","NVFP4","test","bf16","hash",job.folder,"test","parent")
            job.save(kl_calibration=dict(recipe=data.RECIPE))
            self.graph.tokens=0
            with (patch.object(scoring,"step_check",side_effect=[control(1-i*.01) for i in range(n+1)]),
                  patch.object(scoring,"evaluate",side_effect=[full(1-i*.01) for i in range(n//4+1)])):
                state,gains=self.run_job(n)
                self.assertEqual(self.graph.tokens,512000*n)
                self.assertEqual(len(state["checks"]),n)
                self.assertEqual(state["best_slot"],"abab"[n//8-1])
                self.assertTrue(torch.equal(self.run_job(n)[1],gains))
