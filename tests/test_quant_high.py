# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic mixed-context High tests. No model, Hub, or user checkpoint."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer, Gemma4RMSNorm

from heretic import quant_block as qb, quant_calibration as cal, quant_high as hq
from heretic import quant_high_output as out, quant_plus as qp, quant_plus_mix as mix
from heretic import quant_plus_state as pause, quant_resume as qr
from test_quant_block import miniature


class ScheduleTests(TestCase):
    def test_high_only_and_resume(self):
        for mode, percent, active in (("high",None,True), ("high",1,True), ("balanced",None,True),
                                      ("fast",None,False)):
            job = NS(state={})
            cal.enable_for_new_job(job, mode, percent)
            self.assertEqual("block_recipe" in job.state,active)
        old = NS(state={"identity":{}, "joint_recipe":cal.LARGE})
        cal.enable_for_new_job(old, "high", None)
        self.assertNotIn("block_recipe",old.state)

    def test_4m_schedule_and_heldout(self):
        n, m = 4000, sum(hq.VALID_UNITS)
        raw = np.arange((n+m)*1024,dtype="<i4").reshape(-1,1024)
        order = mix.schedule(n+m)
        tok = NS(token_to_id=lambda text: 12, encode=lambda *a,**kw:NS(ids=[1,2]))
        info = dict(tokenizer="tok", mode="high", source_sha256=cal._digest(raw[:n]),
                    chat_windows=mix._chat_rows(order[:n]))
        ids = raw[:n].copy()
        pos = np.broadcast_to(np.arange(1024),ids.shape).copy()
        seg = np.zeros_like(ids)
        for i in info["chat_windows"]:
            ids[i],pos[i],seg[i] = cal._chat_window(tok, order[i], ids[i])
        with patch.object(mix,"collect_mix",return_value=(raw,tok,order,{},[],{},{})):
            plan = hq.prepare(hq.RECIPE, None, None, (ids,pos,seg), info)
        self.assertEqual(json.loads(json.dumps(plan.signature)), plan.signature)
        self.assertTrue(np.any(plan.training[1] == 16383))
        self.assertEqual(plan.budget.steps,1000)
        self.assertEqual(plan.budget.usage(1000), (4096000,2750,
                         {"1024":2600,"4096":50,"8192":50,"16384":50}))
        self.assertEqual(sum(plan.signature["validation"].values()),32)
        self.assertEqual(plan.signature["validation_tokens"],82*1024)
        self.assertEqual(len(plan.budget.anchors()),20)
        used = 0
        for step in range(1000):
            start,count,offset,lengths = plan.budget.cohort(step)
            self.assertLessEqual(start+count,n)
            if step % hq.INTERVAL == 0:
                self.assertEqual(used//1024,plan.budget.anchors()[step//hq.INTERVAL])
                self.assertFalse(plan.training[2][used//1024].any())
            for length in lengths:
                if length > 1024:
                    np.testing.assert_array_equal(plan.training[1].ravel()[used:used+length],np.arange(length))
                    self.assertFalse(plan.training[2].ravel()[used:used+length].any())
                used += length
        self.assertEqual(used,4096000)
        self.assertTrue(np.array_equal(raw[:n][0],np.arange(1024)))

    def test_stop_and_protection(self):
        self.assertFalse(hq.plateau([{"nmse":x} for x in (1.,1.,1.,.998)], 1.))
        self.assertTrue(hq.plateau([{"nmse":1.}]*4, 1.))
        self.assertFalse(hq.protect_tail({"1":.4,"16":.2},{"1":.1,"16":.201}))
        self.assertTrue(hq.protect_tail({"1":.4,"16":.2},{"1":.3,"16":.2}))
        self.assertEqual([i for i in range(61) if out.needs_check(i,60)], list(range(61)))

    def test_long_context_sampling_resets_at_document_boundaries(self):
        layout = hq.spans(hq.VALID_UNITS)
        data = torch.arange(layout[-1].stop*1024).reshape(-1,1024,1)
        values, sequences = out.long_rows(data,layout)
        self.assertEqual((sequences,len(values)),(4,66))
        chunks = values.flatten().split([1,1,32,32])
        for s, chunk in zip(layout[-4:],chunks,strict=True):
            self.assertGreaterEqual(int(chunk.min())-s.start*1024,8191)
            self.assertLess(int(chunk.max()),s.stop*1024)
        with self.assertRaises(ValueError):
            out.long_rows(data,layout[:-4])

    def test_distillation_positions_skip_boundaries(self):
        for n in (1024,4096,8192,16384):
            chosen = out.points(torch.zeros(n))
            self.assertEqual(len(chosen.unique()),8)
            self.assertTrue(((chosen%1024 > 0) & (chosen%1024 < 1023)).all())
        chosen = out.points(torch.arange(1024)//128)
        self.assertTrue(((chosen%128 >= 40) & (chosen%128 <= 118)).all())
        self.assertEqual((chosen//128).tolist(),list(range(8)))

    def test_all_percentages_and_fractional_pages(self):
        for p in range(1,101):
            b = qp.Budget(p)
            s = hq.Schedule(b.windows,percent=p,token_limit=b.tokens)
            self.assertEqual(s.steps,b.steps)
            self.assertEqual(s.usage(s.steps)[0],b.tokens)
            self.assertLessEqual(len(s.anchors()),20)
            self.assertTrue(all(0 <= page < b.windows for page in s.anchors()))
            for step in range(s.steps-21,s.steps):
                start,count,offset,lengths = s.cohort(step)
                self.assertLessEqual(start+count,b.windows)
                self.assertEqual(s.usage(step+1)[0]-s.usage(step)[0],sum(lengths))
                self.assertGreater(min(lengths),0)
            self.assertEqual(sum(int(k)*v for k,v in s.usage(s.steps)[2].items()),b.tokens)

    def test_paged_mixture_never_merges_chats(self):
        # All possible percentages share the same 16,384-page prefix when
        # using the SQLite extension. Check the minimum number of raw pages.
        order = mix.schedule(qp.Budget(100).windows)
        from collections import Counter
        seen = Counter()
        chat = set(mix._chat_rows(order[:qp.SEED_WINDOWS]))
        for i in range(qp.SEED_WINDOWS,len(order)):
            label = order[i]
            if seen[label]%2:
                chat.add(i)
            seen[label] += 1
        for i in range(0,len(order),hq.PAGES):
            group = set(range(i,min(i+hq.PAGES,len(order))))
            if len(group)==hq.PAGES:
                self.assertGreaterEqual(len(group-chat),30)

    def test_validation_beyond_large_plus_budget(self):
        b = qp.Budget(100)
        plus = NS(budget=b,metadata={"tokenizer":"test"},path="cache",job=NS(state={}))
        def read(start,count):
            self.assertGreaterEqual(start,b.windows)
            ids = np.tile(np.arange(start,start+count)[:,None],(1,1024))
            pos = np.tile(np.arange(1024),(count,1))
            seg = np.zeros_like(pos)
            seg[1::2] = pos[1::2]//128
            pos[1::2] %= 128
            return ids,pos,seg
        extra = NS(path="cache",read_batch=read)
        with patch("heretic.quant_plus_unique.prepare_unique",return_value=extra) as mock:
            rows,take,labels = hq._extended_dev(None,None,plus)
        self.assertTrue(mock.call_args.kwargs["validation_only"])
        self.assertEqual(len(labels),82)
        self.assertEqual(len(set(take)),82)
        self.assertTrue((rows[0][take,0] >= b.windows).all())
        self.assertFalse(rows[2][take[26:]].any())
        self.assertEqual(plus.job.state,{})

    def test_16k_forward(self):
        q = torch.randn(1,1,16384,4)
        x = qb.LongAttention(64).apply(q,q,q,scale=.1)
        self.assertEqual(x.shape,(1,16384,1,4))
        torch.testing.assert_close(x[0,-1],torch.nn.functional.scaled_dot_product_attention(
            q[:,:,-1:],q[:,:,-64:],q[:,:,-64:],scale=.1)[0,:,0])

    def test_attention_and_backward_match_dense(self):
        torch.manual_seed(43)
        for window in (None, 5):
            q,k,v = [torch.randn(1,h,27,16,requires_grad=True) for h in (4,2,2)]
            dist = torch.arange(27)[:,None]-torch.arange(27)
            mask = dist>=0
            if window:
                mask &= dist < window
            ref = torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask,scale=.2,
                                                                  enable_gqa=True).transpose(1,2)
            actual = qb.LongAttention(window,7).apply(q,k,v,scale=.2)
            torch.testing.assert_close(ref,actual)
            a,b = [torch.autograd.grad(t.square().mean(),(q,k,v)) for t in (ref,actual)]
            for dx,dy in zip(a,b,strict=True):
                torch.testing.assert_close(dx,dy,rtol=1e-4,atol=1e-7)


class ExactKLTests(TestCase):
    def test_frozen_suffix_gradient(self):
        torch.manual_seed(7)
        cfg = miniature()
        cfg.final_logit_softcapping = 2.
        cfg.vocab_size = 23
        state = Gemma4TextDecoderLayer(cfg,1).eval().state_dict()
        device = torch.device("cpu")
        pos, seg = torch.arange(8)[None],torch.zeros((1,8),dtype=torch.long)
        d = NS(paths=lambda i:{k:k for k in state},read=lambda k,_:state[k])
        reader = NS(pair=lambda k,*a,**kw:(None,state[k]))
        plan = NS(budget=hq.Schedule(80,8))
        norm = Gemma4RMSNorm(cfg.hidden_size).requires_grad_(False)
        head = torch.randn(23,cfg.hidden_size)*.03
        objective = out.OutputKL(NS(plan=plan,reader=reader),cfg,norm,None,head)
        objective.context = (pos,seg)
        objective.train_ref = torch.randn(1,8,23).log_softmax(-1)
        x = torch.randn(1,8,cfg.hidden_size,requires_grad=True)
        with patch.dict(sys.modules,dense31=d):
            loss = objective.loss(x,0,1,1)
        block,ctx = qb._context(cfg,1,state,pos,seg,device)
        weights = {k:state[v] for k,v in qb.NAMES.items() if v in state}
        y = qb.forward(block,x,weights,None,*ctx[0],1)[1]
        z = torch.nn.functional.linear(norm(y),head)
        logq = ((z/2).tanh()*2).log_softmax(-1)
        ref = (objective.train_ref.exp()*(objective.train_ref-logq)).sum(-1).mean()
        torch.testing.assert_close(loss,ref)
        torch.testing.assert_close(torch.autograd.grad(loss,x)[0],torch.autograd.grad(ref,x)[0],
                                   rtol=1e-4,atol=1e-7)


class MixedJobTests(TestCase):
    def test_all_modes_and_paused_high(self):
        for mode in ("balanced","high","high_plus"):
            with self.subTest(mode=mode):
                self._job(mode)

    def test_interrupted_layer_restores_exact_parent_and_student(self):
        self._job("high", force_retry=True)

    def _job(self,mode,force_retry=False):
        from heretic import quant_report, quant_refine
        torch.manual_seed(145)
        cfg = miniature()
        cfg.vocab_size = 32
        job_args = ["--quality",mode]
        if mode=="high_plus":
            job_args.extend(["--gsq-percent","1"])
        job_args.extend(["models","IQ2_S","test"])
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as parent, tempfile.TemporaryFile() as out_file:
            root = Path(tmp).resolve()
            (root/"config.json").write_text('{"text_config":{}}')
            rng = np.random.default_rng(503)
            states = [Gemma4TextDecoderLayer(cfg,i).bfloat16().state_dict() for i in range(2)]
            kind = type("Kind",(),{"name":"Q8_0"})
            tensors, entries = {}, {}
            def decode(packed):
                scales = packed.data[...,:2].view("<f2").astype("<f4")
                return torch.from_numpy((packed.data[...,2:].view("i1")*scales).reshape(packed.shape))
            for i,state in enumerate(states):
                for name in qb.NAMES.values():
                    if name not in state:
                        continue
                    key = str(i)+name
                    shape = state[name].shape
                    raw = np.empty((shape[0],shape[1]//32,34),dtype=np.uint8)
                    raw[...,:2].view("<f2")[:] = .001
                    raw[...,2:] = rng.integers(-60,60,(*raw.shape[:2],32),dtype=np.int8).view("u1")
                    tensors[key] = NS(tensor_type=kind,data=raw,name=name,n_elements=state[name].numel(),
                                      data_offset=parent.tell())
                    parent.write(raw.tobytes())
                    state[name] = (decode(qb.Packed(raw,kind,shape,32))*1.03).bfloat16()
                    entries[key] = NS(load=lambda *a,v=state[name]:v)
            parent.flush()
            head = torch.randn(32,cfg.hidden_size,dtype=torch.bfloat16)*.03
            def pair(key,i,**kwargs):
                if key=="mockembed_tokens.weight":
                    return head,head
                t = tensors[key]
                return None,decode(qb.Packed(t.data,kind,states[i][t.name].shape,32)).bfloat16()
            reader = NS(names={k:k for k in tensors}, tensors=tensors, pair=pair,
                        store=NS(entries=entries),reader=NS(data=NS(flush=lambda:None)))
            data = dict(train=torch.zeros(4,8,dtype=torch.long),validation=torch.randint(32,(2,8)),
                        positions=torch.arange(8).repeat(6,1), segments=torch.zeros(6,8,dtype=torch.long))
            d = NS(cfg=root,work=root,json=json,load_file=lambda *a,**kw:data,dev="cpu",
                   paths=lambda i:{k:str(i)+k for k in states[i]},pre="mock",bf=torch.bfloat16,
                   read=lambda k,_:torch.ones(cfg.hidden_size,dtype=torch.bfloat16) if k=="mocknorm.weight"
                                   else states[int(k[0])][k[1:]],
                   gguf=NS(GGML_QUANT_SIZES={kind:(32,34)}),layerweights=lambda i,device:states[i])
            from safetensors.torch import save_file
            d.capture_name = lambda i: str(root/f"mock-{i}.safetensors")
            d.group = lambda key: key
            for i,state in enumerate(states):
                samples = {}
                for key in qb.NAMES.values():
                    if key in state:
                        width = state[key].shape[1]
                        samples[key] = torch.randn(12,width)
                        samples[key+"_ms"] = torch.ones(width)
                save_file(samples, d.capture_name(i))
            iq = NS(SAMPLES=6,imp_x=lambda t,g:(t[g],t[g+"_ms"],t[g][:6]))
            def unpack(data,kind,shape,*a,**kw):
                return decode(qb.Packed(data,kind,shape,32))
            def arrays(n):
                ids = rng.integers(0,32,(n,8),dtype=np.int32)
                pos = np.tile(np.arange(8,dtype=np.int32),(n,1))
                return ids,pos,np.zeros_like(pos)
            v = hq._arrange(arrays(82),list(range(82)),hq.VALID_UNITS,1)
            train = hq.arrange_cycle(arrays(80),["topic"]*80,1)
            plus_mode = mode=="high_plus"
            budget = hq.Schedule(80,8,percent=1 if plus_mode else None)
            plan = hq.Plan(budget,train,tuple(torch.from_numpy(a).long() for a in v),dict(mode=mode))
            def run(job):
                job.high_plan = plan
                plus = NS(budget=budget,job=job,metadata={}) if plus_mode else None
                return qb.refine_blocks(out_file,parent=parent,job=job,plus=plus,
                                        selected=[1] if mode=="balanced" else None)
            def fresh():
                job = qr.active
                job.state.update(block_recipe=hq.RECIPE,block_data=plan.signature)
                if not plus_mode:
                    job.state.update(joint_recipe=cal.LARGE,joint_calibration={})
                job.bind("models","IQ2_S","demo","sig","tok",root,"alloc",None)
                return job
            with (patch.object(qr,"HOME",root/"jobs"),patch.object(qp,"LENGTH",8),
                  patch.object(out,"LONG_CONTEXT",64),
                  patch.dict(sys.modules,dense31=d,iq31=iq,capture_dense31=NS(Gemma4TextConfig=lambda **kw:cfg)),
                  patch("heretic.quant_repair._unpack",unpack),
                  patch.object(quant_report,"_Weights",return_value=reader),
                  patch.object(quant_refine,"_PagedEmbedding",return_value=head),
                  patch.object(qb.Packed,"decode",decode)):
                original = {key:t.data.copy() for key,t in tensors.items()}
                if force_retry:
                    from heretic.quant_block_guard import save_scales
                    seen = []
                    def edit(config,i,state,packed,stream,device,**kw):
                        seen.append(i)
                        if i == 0:
                            stream.teacher,stream.student = qb.propagate(config,i,state,packed,stream,device,1)
                            return None,dict(layer=i,steps=1,accepted=False,processed_train_tokens=1,
                                             attempts=[dict(oom=False)])
                        scale = {k:p.scaled(torch.full(p.data.shape[:2],1.01)) for k,p in packed.items()}
                        entry = save_scales(qr.active,i,scale)
                        for p in scale.values():
                            p.data[:,0,2] ^= 1
                        stream.teacher,stream.student = qb.propagate(config,i,state,scale,stream,device,1)
                        return scale,dict(layer=i,projections=list(packed),steps=1,accepted=True,
                                          best_step=1,before_nmse=.3,after_nmse=.1,
                                          attempts=[dict(oom=False)],processed_train_tokens=1,
                                          scale_patch=entry,code_search=dict(changed_codes=1),
                                          block_comparison=dict(selected="rows",scale_step=1,
                                                                scale_rows={},scale_only=.2))
                    validate = out.OutputKL.validate
                    history = []
                    def evaluate(output,stream,depth):
                        result = validate(output,stream,depth)
                        history.append((result,stream.student.clone()))
                        if len(history)==4:
                            raise KeyboardInterrupt
                        if len(history) in (3,5):
                            return dict(result,kl=result["kl"]+100)
                        return result
                    with patch.object(qb,"run_layer",edit),patch.object(out.OutputKL,"validate",evaluate):
                        with self.assertRaises(KeyboardInterrupt),qr.session(job_args):
                            job = fresh()
                            run(job)
                        self.assertEqual(len(job.state["blocks"]),1)
                        self.assertEqual(job.state["joint_retry"]["end"],2)
                        self.assertEqual(len(job.state["block_output_checks"]),2)
                        for name,t in tensors.items():
                            if name.startswith("1"):
                                t.data[:] = 0
                        with qr.session(["--resume",job.key]):
                            report = run(qr.active)
                    self.assertEqual(seen,[0,1])
                    self.assertEqual(report["full_output_checks"][-1]["decision"],"rollback")
                    self.assertFalse(any(r["accepted"] for r in report["layers"]))
                    for k,t in tensors.items():
                        np.testing.assert_array_equal(t.data,original[k])
                    self.assertEqual(history[0][0]["kl"],history[-1][0]["kl"])
                    torch.testing.assert_close(history[3][1],history[4][1],rtol=0,atol=0)
                    plain = qb.Streams(history[0][1],history[0][1],*plan.validation[1:],0,
                                       public=NS(layout=hq.spans(hq.VALID_UNITS)))
                    for i,st in enumerate(states):
                        p = {k:qb.Packed(tensors[str(i)+v].data,kind,st[v].shape,32)
                             for k,v in qb.NAMES.items() if v in st}
                        plain.teacher,plain.student = qb.propagate(cfg,i,st,p,plain,torch.device("cpu"),1)
                    torch.testing.assert_close(plain.student,history[-1][1],rtol=0,atol=0)
                    return
                with qr.session(job_args):
                    result = run(fresh())
                self.assertEqual([c["depth"] for c in result["full_output_checks"]],[0,1,2])
                for row in result["layers"]:
                    if not row.get("forward_only"):
                        self.assertEqual(row["block_comparison"]["scale_step"],2)
                        self.assertEqual(row["block_comparison"]["code_cap_pct"],2)
                        for name,total in row["block_comparison"]["total_codes"].items():
                            self.assertLessEqual(100*row["code_search"]["changed_by_projection"][name],2*total)
                self.assertEqual(result["validation_windows"],32)
                self.assertEqual(result["processed_train_tokens_total"],640*(1 if mode=="balanced" else 2))
                self.assertEqual(len(result["layers"][-1]["output_kl"]),1)
                self.assertTrue(result["layers"][-1]["tail_protected"])
                if mode!="high":
                    return
                wanted = {key:t.data.copy() for key,t in tensors.items()}
                for key,t in tensors.items():
                    t.data[:] = original[key]
                update = qb.CodeSearch.update
                calls = 0
                def stop(search,lr):
                    nonlocal calls
                    update(search,lr)
                    calls += 1
                    if calls==31:
                        self.assertTrue(pause.defer_pause())
                with (self.assertRaises(KeyboardInterrupt),qr.session(job_args),
                      patch.object(qb.CodeSearch,"update",stop)):
                    job = fresh()
                    run(job)
                self.assertEqual(job.state["plus_progress"]["step"],11)
                with qr.session(["--resume",job.key]):
                    resumed = run(qr.active)
                self.assertEqual(result["full_output_checks"],resumed["full_output_checks"])
                for a,b in zip(result["layers"],resumed["layers"],strict=True):
                    self.assertEqual(a["validation"],b["validation"])
                    self.assertEqual(a["output_kl"],b["output_kl"])
                for key,t in tensors.items():
                    np.testing.assert_array_equal(wanted[key],t.data)
