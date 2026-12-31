# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small deterministic tests of the real optimizer, selection and resume transitions."""
import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from heretic import quant_resume, quantization as q, qwen4_refine as wf
from heretic.qwen4_refine_weights import Shape


def score(kl, hits, long_kl=.5):
    metrics = dict(kl_divergence=kl, top1_matches=hits, positions=100, top1_agreement_pct=float(hits))
    return dict(selection=dict(token_ids_sha256="stable",sequences=8,metrics=metrics,
                               long_context_8192_plus=dict(metrics,kl_divergence=long_kl)),
                harmless_alpaca=metrics,metrics=metrics,layers=[dict(hidden_state_nmse=.08)])


class Simulated:
    def __init__(self):
        self.shape = Shape(2,3,16,16)
        self.rt = SimpleNamespace(config=SimpleNamespace(hc_count=1))
        self.experts = self
        self.device = torch.device("cpu")
        self.rows = []
        self.search = []
        self.cancel_at = None

    def gradient(self,ids,slot,gains,total):
        if self.cancel_at==("grad",int(ids[0,0])):
            self.cancel_at = None
            raise KeyboardInterrupt
        self.rows.extend(ids[:,0].tolist())
        return .25*ids.numel()/total, torch.full_like(gains,ids.numel()/total)

    def inputs(self,batches):
        return batches

    def start(self, batches):
        return [torch.zeros(*x.shape,16,dtype=torch.bfloat16) for x,_ in batches]

    def hessian_layer(self,i,hidden,batches,*,slot,target,gains):
        if self.cancel_at==("search",i):
            self.cancel_at = None
            raise KeyboardInterrupt
        assert target!=slot and all((x==i).all() for x in hidden)
        self.search.append((i,target))
        for x in hidden:
            x.add_(1)
        return dict(codes=3,scales=4,sha256="seal")

    def verify(self,slot,seals):
        assert slot in ("a","b") and len(seals) in (1,2)


class RefinementTests(TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(quant_resume,"HOME",self.home))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.multiple(wf,LENGTH=16,WINDOWS=5,HESSIAN_WINDOWS=3))
        self.enterContext(patch.object(wf,"_capacity",return_value=2))
        self.enterContext(patch.object(wf,"_calibration",side_effect=lambda j,f,t,n:
            torch.arange(n*5).reshape(n,5,1).expand(n,5,16)))
        self.graph = Simulated()

    def job(self,key=1,mode="refine"):
        j = quant_resume.Job(f"{key:032x}",["--quality",mode,"--protect-ara","parent","receipt","test"])
        j.bind("output/model","NVFP4","test","teacher","tokenizer",j.folder,"test","parent")
        return j

    def run_work(self,job):
        return wf._optimize(self.graph,job,self.home,"tokenizer",wf.MODES[job.state["args"][1]])

    def test_dispatch_only_separate_w4a16(self):
        for mode,steps in (("refine",8),("refine16",16),("refine24",24),("refine32",32)):
            self.assertEqual(q.REFINE_MODES[mode],steps)
            parent = dict(nvfp4_mode="W4A16",source="output/model",profile="NVFP4")
            with (patch("heretic.quant_repair._approved_pair",return_value=(None,None,parent)),
                  patch("heretic.quant_repair._idle"),patch.object(wf,"refine",return_value=True) as go):
                q._dispatch(["--quality",mode,"--protect-ara","id","receipt","name"])
                go.assert_called_once_with("output/model",parent,"name",mode)
            with self.assertRaises(ValueError):
                q.run("output/model","NVFP4","name",prior=parent,save_mode="replace",quality_mode=mode)
            for activation in ("W4A4","W4A8"):
                with self.assertRaises(ValueError):
                    q.run("output/model","NVFP4","name",prior=dict(parent,nvfp4_mode=activation),
                          save_mode="separate",quality_mode=mode)

    def test_all_schedules_alternate_slots_and_never_revisit_tokens(self):
        for steps, mode in enumerate(wf.MODES,1):
            self.graph=Simulated()
            count = steps*8
            with patch("heretic.qwen4_refine_eval.evaluate",side_effect=[
                    score(1-i*.01,70+i) for i in range(count//4+1)]):
                state,gains = self.run_work(self.job(steps,mode))
            self.assertEqual(self.graph.rows,list(range(count*5)))
            self.assertEqual([r["step"] for r in state["comparisons"]],list(range(0,count+1,4)))
            self.assertTrue(all(t['tokens']==80 and abs(t['kl']-.25)<1e-6 for t in state['updates']))
            self.assertEqual([s for i,s in self.graph.search if i==0],list("abab"[:steps]))
            self.assertEqual(state["best_slot"],"ab"[(steps-1)%2])
            self.assertTrue(torch.allclose(gains,torch.full_like(gains,1-.001*count)))

    def test_mid_step_and_mid_search_resume_preserve_previous_winner(self):
        with patch("heretic.qwen4_refine_eval.evaluate",side_effect=[
                score(1,80),score(.8,80),score(.7,79),score(.6,85,.51),score(.6,82)]) as compare:
            job=self.job(1,"refine16")
            self.graph.cancel_at=("grad",2)
            with self.assertRaises(KeyboardInterrupt):
                self.run_work(job)
            job=quant_resume.Job(job.key)
            self.assertEqual(job.state["w4a16"]["row"],2)
            self.graph.cancel_at=("search",1)
            with self.assertRaises(KeyboardInterrupt):
                self.run_work(job)
            job=quant_resume.Job(job.key)
            self.assertEqual(len(job.state["w4a16"]["probe"]["seals"]),1)
            self.graph.cancel_at=("grad",22)
            with self.assertRaises(KeyboardInterrupt):
                self.run_work(job)
            state,gains=self.run_work(quant_resume.Job(job.key))
            self.assertEqual(self.graph.rows,list(range(80)))
            self.assertEqual(self.graph.search,[(0,"a"),(1,"a")]*2)
            self.assertEqual([r["accepted"] for r in state["comparisons"]],[True,True,False,False,True])
            self.assertTrue(torch.allclose(gains,torch.full_like(gains,.992)))
            self.run_work(quant_resume.Job(job.key))
            self.assertEqual(compare.call_count,5)

    def test_never_promote_worse_quality_or_resume_corrupt_gains(self):
        with patch("heretic.qwen4_refine_eval.evaluate",side_effect=[
                score(.1,85),score(.1,90),score(.11,92)]):
            job=self.job()
            state,gains=self.run_work(job)
        self.assertEqual(state["best_tag"],"baseline")
        self.assertEqual(state["unaccepted"]["tag"],"round-1-scale")
        self.assertTrue(torch.allclose(gains,torch.full_like(gains,.996)))
        job.path(f"scale{state['index']}.bin").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            self.run_work(quant_resume.Job(job.key))

    def test_preserve_unaccepted_hessian_bytes_without_promoting_them(self):
        with patch("heretic.qwen4_refine_eval.evaluate", side_effect=[
                score(.1,90),score(.2,90),score(.08,89),score(.15,88),score(.09,85)]):
            job=self.job(1,"refine16")
            state,gains=self.run_work(job)
            self.assertEqual(self.graph.search,[(0,"a"),(1,"a"),(0,"b"),(1,"b")])
            self.assertEqual(state["best_tag"],"baseline")
            self.assertEqual(state["unaccepted"]["slot"],"a")
            self.assertEqual(state["unaccepted"]["tag"],"round-1-hessian-kl")
            with patch.dict("os.environ",HERETIC_INK_PROGRESS="1"), patch.object(quant_resume,"progress") as send:
                _,resumed=self.run_work(quant_resume.Job(job.key))
            self.assertTrue(torch.equal(gains,resumed))
            self.assertEqual(sum("report" in call.kwargs for call in send.call_args_list),5)
