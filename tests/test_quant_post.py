# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiny synthetic GGUF slots, no network, model, or calibration assets."""
from collections import Counter
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from heretic import quant_calibration as cal, quant_post as post, quant_resume as qr
from heretic import quant_refine as ref, quant_refine_guard as guard, quant_refine_data as data
from heretic import quant_bench_data as bench
from test_quant_refine import quality


def sample(n):
    q = quality(n)
    q["benchmark"] = dict(version=bench.VERSION,tokens_per_split=bench.BUDGET)
    for split,part in (("REPORT",q),("SELECTION",q["selection"])):
        def stats(total,hits):
            return dict(part["metrics"],positions=total,top1_matches=hits,
                        top1_agreement_pct=100*hits/total,kl_max=2.)
        groups = {k:stats(v-1,(v-1)//2) for k,v in bench.QUOTAS.items()}
        part.update(input_set=f"{bench.VERSION}.{split}",input_tokens=bench.BUDGET,
                    sequences=len(groups),sequence_length=bench.LIMIT,by_group=groups,
                    metrics=stats(bench.BUDGET-len(groups),sum(m["top1_matches"] for m in groups.values())))
    return q


class Embedded(unittest.TestCase):
    def test_paired_input_switch_is_scoped(self):
        d = NS(store="paired",reference_store="bf16")
        with patch.dict(sys.modules,dense31=d):
            with self.assertRaises(KeyboardInterrupt),post._reference():
                self.assertEqual(d.store,"bf16")
                raise KeyboardInterrupt
            self.assertEqual(d.store,"paired")

    def test_modes_and_legacy(self):
        for mode, percent, variant, steps in (
                ("balanced",None,"refine",8), ("high",None,"refine16",16),
                ("high",1,"refine24",24), ("high",100,"refine24",24)):
            job = NS(state={})
            cal.enable_for_new_job(job,mode,percent)
            self.assertEqual(job.state["post_recipe"],dict(mode=variant,steps=steps,recipe=post.RECIPE))
            self.assertEqual("kl_recipe" in job.state,mode=="high")
        for job,mode in [(NS(state={}),"fast"),(NS(state={"identity":{}}),"high")]:
            cal.enable_for_new_job(job,mode,None)
            self.assertNotIn("post_recipe",job.state)

    def test_replay_separate_slots(self):
        for preset,slot,improve in (("balanced","c",True),("high","a",False),("high_plus","b",True)):
            with self.subTest(preset=preset), TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                with patch.object(qr,"HOME",root):
                    self.run_job(root,preset,slot,improve)

    def run_job(self,root,preset,slot,improve):
        cfg = post.policy(preset)
        steps = cfg["steps"]
        job = qr.Job("f"*32, ["--quality",preset,"models","IQ2_S","demo"])
        digest = hashlib.sha256(b"sealed").hexdigest()
        job.state.update(post_recipe=cfg,slot=slot,digest=digest,tag="fast_q4_k")
        job.bind("models","IQ2_S","demo","sig","tok",root,"alloc",None)
        original = job.path(slot+".part")
        original.write_bytes(b"sealed")
        job.benchmark = ({s:[dict(label=k) for k in bench.QUOTAS] for s in bench.SPLITS},
                         dict(SELECTION="dev",REPORT="report"))
        prior = dict(plan={"mock":"IQ2_S"},actual_bpw=2.75,target_bpw=2.75,quality=sample(.5))
        def build(*args, **kw):
            self.assertEqual(kw,dict(steps=steps,recipe=post.RECIPE))
            info = dict(recipe=post.RECIPE,sha256="data",tokens=steps*512000,
                        tokens_per_window=data.UNIT,guard=dict(tokens=data.GUARD,sha256="valid"),
                        windows=dict(Counter(data._domains()*4*steps)),
                        group_tokens={k:4*n for k,n in data.bench.QUOTAS.items()},
                        languages={},tasks={},sources=[],source_sha256="source",web_tokens=1000)
            return (),info,[]
        seen = []
        def fit(child,source,target,schedule,start,rate):
            self.assertNotEqual(original,target)
            self.assertNotEqual(source,target)
            if start==4 and len(seen)==1:
                seen.append("pause")
                child.save("refine 4/"+str(steps),scale_progress=dict(signature="saved"))
                raise KeyboardInterrupt
            if start==4:
                self.assertEqual(child.state["scale_progress"]["signature"],"saved")
                self.assertEqual(source.read_bytes(),bytes([0]) if improve else b"sealed")
            self.assertEqual(len(schedule["batches"]),steps)
            seen.append(start)
            child.state["scale_teacher"] = {"signature":"teacher"}
            child.state.setdefault("refine_guard_scores",{})
            target.write_bytes(bytes([start]))
            return [dict(tokens=512000,positions=32000,cache_hit=False,
                    guard=dict(retained={},accepted=True)) for _ in range(4)], hashlib.sha256(bytes([start])).hexdigest()
        def measure(path,*args):
            return sample(.3 if improve and path.read_bytes()==bytes([0]) else .6),0.
        def propose(child,parent,*args):
            child.save(code_digest=child.state["digest"])
            return parent
        fake = NS(inspect=lambda *a,**kw:dict(prior))
        with (patch.dict(sys.modules,export31=fake),
              patch("heretic.quant_refine_mix.build",side_effect=build),
              patch.object(guard,"validate"),patch.object(guard,"baseline",return_value=dict(positions=8,kl=.4,top1=90)),
              patch.object(ref,"_measure",side_effect=measure) as measured,
              patch.object(ref,"_proposal",side_effect=propose) as iq,
              patch.object(ref,"_fit",side_effect=fit)):
            with self.assertRaises(KeyboardInterrupt):
                post.run(job,prior)
            self.assertFalse(job.post_active)
            resumed = qr.Job(job.key)
            resumed.benchmark = job.benchmark
            self.assertEqual(resumed.state["stage"],f"scale KL 4/{steps}")
            output,result = post.run(resumed,prior)
            self.assertEqual(seen,[0,"pause",*range(4,steps,4)])
            self.assertEqual(original.read_bytes(),b"sealed")
            self.assertNotEqual(output,slot)
            self.assertEqual(resumed.state["digest"],digest)
            self.assertEqual(resumed.path(output+".part").read_bytes(),bytes([0]))
            self.assertEqual(iq.call_count,steps//8+1)
            self.assertEqual(measured.call_count,steps//4)
            report = result["refinement"]
            self.assertEqual(report["tokens"],steps*512000)
            self.assertEqual(report["passed"],improve)
            self.assertTrue(report["baseline_reused"])
            self.assertFalse(report["stopped_early"])
            resumed.state["digest"] = "changed"
            with self.assertRaisesRegex(ValueError,"another parent"):
                post.PostJob(resumed)
