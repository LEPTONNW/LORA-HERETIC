# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic prompt layouts, tiled attention gradients and checkpoint rollback."""
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_refine_data as data, quant_refine_mix as mix, quant_refine_guard as guard
from heretic import quant_refine_attention as att, quant_resume as resume, quant_scale as scale
from heretic import quant_plus_mix, quant_calibration, quant_bench_data as bench
from heretic.quant_teacher import TeacherCache

if __package__:
    from .test_quant_scale import decoder, job_fixture
else:
    from test_quant_scale import decoder, job_fixture


def fake_render(messages,tools=None):
    markers = sum(m["content"].count(data.MARK) for m in messages)
    return [2,4]+[3,5]*markers+([6,7,8] if tools else [])+[1]


def score(value):
    return dict(kl=value,top1=65.,positions=321)


class GuardTests(TestCase):
    def test_layout_distinct_guard_and_each_step_quota(self):
        for steps in mix.MODES.values():
            order,train,held = data._order(steps)
            self.assertEqual(len(set(train+held)),steps*512+64)
            self.assertTrue(max(train+held)<len(order))
            info = dict(tokens=512000*steps,tokens_per_window=2000,recipe=mix.RECIPE,sha256="fake",
                        guard=dict(tokens=data.GUARD,sha256="guard"),
                        windows=dict(Counter(data._domains()*steps*4)),
                        group_tokens={k:4*n for k,n in bench.QUOTAS.items()})
            schedule = quant_calibration.kl_schedule(info,steps)
            self.assertEqual(schedule["updates_per_step"],1)
            self.assertEqual(schedule["batches"],schedule["iq_batches"])
            for batch in schedule["batches"]:
                counts = Counter(schedule["domains"][i] for i in batch)
                self.assertEqual({k:n*data.UNIT for k,n in counts.items()},info["group_tokens"])
                self.assertEqual(len(batch)*125,32000)
        with TemporaryDirectory() as directory,job_fixture() as (job,_):
            def collect(*args,source_order,**kwargs):
                ids = np.random.default_rng(42).integers(100,220000,(len(source_order),1024),dtype=np.int32)
                return ids,None,None,None,[],None,None
            folder = Path(directory).resolve()
            with (patch.object(quant_plus_mix,"collect_mix",side_effect=collect),
                  patch.object(bench,"_render",return_value=(fake_render,None,NS(
                      token_to_id=lambda _:3,decode=lambda *a,**kw:"")))):
                arrays,info,rows = mix.build(folder,folder,"test",steps=8)
            ids,pos,seg,scored = arrays
            self.assertEqual(ids.shape,(8*256,2000))
            self.assertEqual(scored.shape,(8*256,125))
            self.assertEqual(scored[0,0],0)
            self.assertEqual(scored[0,-1],1998)
            self.assertNotIn(999,scored[0])
            self.assertEqual(list(pos[49:54].ravel()),list(range(10000)))
            self.assertEqual(len(rows),50)
            self.assertEqual(sum(len(r["ids"]) for r in rows),64000)
            self.assertEqual(max(len(r["ids"]) for r in rows),15000)
            self.assertTrue(any(7 in r["ids"] for r in rows if r["label"]=="tools"))
            job.state.update(kl_calibration=info,refine_steps=8)
            job.refine_guard,job.benchmark=rows,({"REPORT":[],"SELECTION":[]},{})
            guard.validate(job)
            job.benchmark[0]["SELECTION"].append(rows[0])
            with self.assertRaisesRegex(ValueError,"overlap"):
                guard.validate(job)
            job.benchmark[0]["SELECTION"].clear()
            cache = TeacherCache(job,mix.schedule(info,8),262144)
            self.assertEqual(cache.size,4194304000)
            rows[0]["ids"][1]+=1
            with self.assertRaisesRegex(ValueError,"changed"):
                guard.validate(job)

    def test_tiled_attention_output_and_gradient(self):
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        torch.manual_seed(99)
        n=631
        module=NS(config=NS(_refine_safe=True),num_key_value_groups=2,is_causal=True)
        for local in [None,117]:
            q,k,v=[torch.randn(1,h,n,16,requires_grad=True) for h in (4,2,2)]
            p=torch.arange(n)
            mask=p[None,:]>p[:,None]
            if local:
                mask=mask | (p[None,:]<=p[:,None]-local)
            mask=torch.zeros((n,n)).masked_fill(mask,torch.finfo(q.dtype).min)
            expected=sdpa_attention_forward(module,q,k,v,mask[None,None],scaling=.25,is_causal=False)[0]
            with patch.object(att,"SHORT",64):
                actual=att._attention(module,q,k,v,None,scaling=.25,sliding_window=local)[0]
            torch.testing.assert_close(actual,expected,atol=2e-6,rtol=1e-5)
            delta=torch.randn_like(expected)
            a=torch.autograd.grad(actual,(q,k,v),delta)
            b=torch.autograd.grad(expected,(q,k,v),delta)
            torch.testing.assert_close(a,b,atol=6e-6,rtol=1e-4)

    def test_teacher_and_gradient_pass_preserve_complete_context(self):
        with decoder() as (model,shapes),patch.multiple(att,UNIT=32,SHORT=16):
            att.bind(model)
            model.stride=4
            params={}
            for i,name,shape in shapes:
                params.setdefault(i,{})[name]=torch.ones(shape)
            for n in (32,160):
                pos=np.arange(n) if n==160 else np.tile(np.arange(16),2)
                seg=np.zeros(n) if n==160 else np.repeat(np.arange(2),16)
                model.training=(np.arange(n).reshape(-1,32)%41,pos.reshape(-1,32),seg.reshape(-1,32),
                                np.tile(np.arange(1,32,4),(n//32,1)))
                model.refine_domains=(["long"] if n==160 else ["code"])*(n//32)
                indices=list(range(n//32))
                self.assertEqual(att.extent(model,indices,1),n//32)
                if n==160:
                    with self.assertRaisesRegex(ValueError,"Split"):
                        att.extent(model,indices[1:],2)
                teacher=model.teacher_logits(indices,prefetch=False,width=1,notify=lambda *a:None)
                self.assertEqual(model.pos.shape,(1,160) if n==160 else (2,16))
                self.assertEqual(teacher.shape,(n//4,41))
                loss,grad=scale.gradients(model,indices,teacher,params,prefetch=False,width=1)
                self.assertTrue(np.isfinite(loss))
                self.assertTrue(all(g.isfinite().all() for layer in grad.values() for g in layer.values()))

    def test_fixed_validation_uses_rounded_scale_bytes_and_keeps_source(self):
        from enum import Enum
        with decoder() as (model,_),job_fixture() as (job,_):
            d = sys.modules["dense31"]
            head = d.pre+"embed_tokens.weight"
            local = "self_attn.o_proj.weight"
            key = d.paths(0)[local]
            weight = d.read(key)
            kind = Enum("Kind",["Q4_0"]).Q4_0
            d.gguf = NS(GGML_QUANT_SIZES={kind:(32,18)})
            buf = np.zeros((*weight.shape[:1],weight.shape[1]//32,18),dtype=np.uint8)
            buf[...,:2].view("<f2")[:] = 1.
            model.reader.tensors[key]=NS(name=key,data=buf,n_elements=weight.numel(),tensor_type=kind)
            model.reader.store=NS(entries={head:NS(shape=model.head.shape)})
            checks=[]
            def pair(name,layer,rows=None,measure=True,packed=None):
                if name==head:
                    start,n=rows
                    values=model.head[start:start+n]
                    return values,values
                value = d.read(name).to(model.dtype)
                if name==key and packed is not None:
                    checks.append(packed[0,0,:2].view("<f2").item())
                    return value,value*checks[-1]
                return value,value
            model.reader.pair=pair
            job.refine_guard=[dict(label=k,ids=list(range(12))) for k in bench.QUOTAS]
            gains={0:{local:torch.full(buf.shape[:2],1.003)}}
            with patch.object(guard,"GUARD",len(job.refine_guard)*12),patch.object(bench,"LIMIT",15):
                stats=guard._measure(job,model.reader,gains,"test",True,torch.device("cpu"))
            self.assertEqual(checks,[float(np.float16(1.003))])
            self.assertEqual(stats["positions"],len(bench.QUOTAS)*11)
            self.assertTrue(np.isfinite(stats["kl"]))
            self.assertTrue((buf[...,:2].view("<f2")==1.).all())

    def test_reject_restore_resume_momentum_and_scales(self):
        with job_fixture() as (job,schedule), decoder() as (model,shapes),patch("builtins.print"):
            job.state.update(refine_steps=8)
            job.state["kl_calibration"]["guard"]=dict(sha256="held")
            job.guard_before=score(1.)
            schedule.update(guard_sha256="held",updates_per_step=1,cache_windows=1,rolling=True)
            model.refine_domains=["code","general"]*2
            model.refine_steps=8
            cache=TeacherCache(job,schedule,41)
            def accumulate(model,cache,job,params,indices,step,signature,span):
                for layer in params.values():
                    for p in layer.values():
                        p.grad=torch.full_like(p,1. if step==1 else -3.)
                return dict(kl=.123,retries=0),False
            kwargs=dict(segment=(0,2,.001))
            with (patch.object(scale,"_accumulate",side_effect=accumulate),
                  patch.object(guard,"measure",side_effect=[score(.9),KeyboardInterrupt]),
                  self.assertRaises(KeyboardInterrupt)):
                scale._train(model,cache,job,schedule,shapes,**kwargs)
            restored=resume.Job(job.key)
            restored.guard_before=score(1.)
            saved=restored.state["scale_progress"]
            self.assertEqual(len(saved["history"]),1)
            first,first_moments,_=scale._restore(restored,shapes,saved["signature"])
            with (patch.object(scale,"_accumulate",side_effect=accumulate),
                  patch.object(guard,"measure",return_value=score(.95))):
                params,history=scale._train(model,TeacherCache(restored,schedule,41),
                                             restored,schedule,shapes,**kwargs)
            self.assertEqual([r["guard"]["accepted"] for r in history],[True,False])
            self.assertEqual(history[-1]["guard"]["retained"]["kl"],.9)
            ready=resume.Job(job.key)
            _,moments,_=scale._restore(ready,shapes,saved["signature"])
            torch.testing.assert_close(first,params,rtol=0,atol=0)
            torch.testing.assert_close(first_moments,moments,rtol=0,atol=0)
