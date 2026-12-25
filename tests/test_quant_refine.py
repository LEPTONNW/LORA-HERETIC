# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small CPU tensors, generated GGML blocks and private temporary files only."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_refine as ref, quant_resume as resume, quant_scale as scale
from heretic import quant_repair as repair, quantization as q, quant_codes as codes
from heretic import quant_groups as groups
from heretic.quant_teacher import TeacherCache
if __package__:
    from .test_quant_scale import decoder, job_fixture
    from . import test_quant_codes as fixtures
else:
    from test_quant_scale import decoder, job_fixture
    import test_quant_codes as fixtures


def quality(value, report=None):
    def stats(n):
        return dict(positions=100, top1_matches=88, top1_agreement_pct=88.,
                    vocabulary=262144, kl_direction="source || gguf", unit="nats",
                    kl_divergence=n, kl_p95=n*2)
    final = value if report is None else report
    return dict(schema=2, source_files=["teacher"], source_dtype="BF16", evaluation="test",
                device="cpu", input_set="test", token_ids_sha256="report",
                metrics=stats(final), selection=dict(metrics=stats(value), token_ids_sha256="dev"),
                layers=[dict(selection_hidden_state_nmse=value, hidden_state_nmse=final)])


class RefineTests(TestCase):
    def test_summary_uses_report_and_ranking_uses_selection(self):
        item = quality(.125, report=.875)
        with (patch.object(ref, "quality_report", return_value=item),
              patch.object(torch.cuda, "is_available", return_value=False),
              patch("builtins.print") as log):
            measured, _ = ref._measure("unused", "round-1-scale", {})
        self.assertIn("report KL 0.8750000", log.call_args.args[0])
        self.assertIn("mean layer NMSE 0.875", log.call_args.args[0])
        self.assertEqual(ref._rank(measured)[1], .125)

    def test_phase_limits_allocator_and_cleans_up_after_interrupt(self):
        from heretic import quant_memory as memory
        gpu = torch.device("cuda:0")
        budget = memory.Budget(20*scale.GIB, 3*scale.GIB, 0, 20*scale.GIB)
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "get_per_process_memory_fraction", return_value=.8),
              patch.object(torch.cuda, "set_per_process_memory_fraction") as limit,
              patch.object(torch.cuda, "mem_get_info", return_value=(17*scale.GIB, budget.total)),
              patch.object(torch.cuda, "memory_allocated", return_value=0),
              patch.object(torch.cuda, "synchronize") as sync,
              patch.object(torch.cuda, "empty_cache") as clear,
              patch.object(memory, "_snapshot", return_value=budget)):
            with self.assertRaises(KeyboardInterrupt), ref._vram_phase("test"):
                limit.assert_called_once_with(.75, gpu)
                raise KeyboardInterrupt
            limit.assert_called_with(.8, gpu)
            sync.assert_called_once_with(gpu)
            clear.assert_called_once_with()

    def test_physical_pressure_shrinks_batches_before_oom_and_can_recover(self):
        model = NS(device=torch.device("cuda:0"), safe=False, prefetch_ok=lambda: True)
        with (patch.object(scale, "device_room", return_value=19*scale.GIB),
              patch.object(torch.cuda, "memory_reserved", return_value=10*scale.GIB),
              patch.object(torch.cuda, "memory_allocated", return_value=7*scale.GIB),
              patch.object(torch.cuda, "empty_cache") as clear,
              patch.object(torch.cuda, "mem_get_info", side_effect=[
                  (2*scale.GIB, 24*scale.GIB), (5*scale.GIB, 24*scale.GIB),
                  (19*scale.GIB, 24*scale.GIB)])):
            self.assertEqual(scale._refine_plan(model, 16), (2, 1, False))
            clear.assert_called_once_with()
            self.assertEqual(scale._refine_plan(model, 14, backward=True), (14, 4, True))

    def test_teacher_oom_retries_only_unwritten_windows_and_preserves_logits(self):
        with job_fixture() as (job, schedule), decoder() as (model, _):
            indices = [0, 1, 2, 3]
            schedule["batches"] = [indices]
            cache = TeacherCache(job, schedule, 41).reuse_across_jobs(job.folder/"shared")
            model.prepare_batch(indices)
            expected = model.ref.clone()
            model.ref = None
            compute = model.teacher_logits
            calls = []
            def run(batch, **kwargs):
                calls.append(list(batch))
                if batch == [2, 3]:
                    raise torch.cuda.OutOfMemoryError("simulated")
                return compute(batch, **kwargs)
            def plan(model, n):
                return min(2,n), min(2,n), False
            with (patch.object(scale, "_refine_plan", side_effect=plan),
                  patch.object(model, "teacher_logits", side_effect=run),
                  patch.object(resume, "progress") as updates):
                scale._build_reference(model, cache, indices, 3)
            self.assertEqual(calls, [[0,1], [2,3], [2], [3]])
            self.assertTrue(model.safe)
            self.assertIsNone(model.source_head)
            self.assertIsNone(model.ref)
            self.assertIsNone(model.x)
            updates.assert_called_with(phase="Refine", done=2, total=32, detail="BF16 4-4/4 · 2/2")
            result = scale.normalize_logits(cache.read(indices).float())
            torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_dispatch_is_separate_only(self):
        meta = dict(source="output", profile="IQ2_S")
        args = ["--quality","refine","a"*32,"b"*64,"model-Refine"]
        self.assertTrue(resume._resumable(args))
        with (patch.object(repair, "_approved_pair", return_value=(None,None,meta)),
              patch.object(repair, "_idle"), patch.object(q, "run", return_value=True) as run):
            q._dispatch(args)
            run.assert_called_once_with("output", "IQ2_S","model-Refine",prior=meta,
                                        save_mode="separate",quality_mode="refine")
            for mode in ref.MODES:
                q._dispatch(["--quality",mode,"--protect-ara",*args[2:]])
                run.assert_called_with("output", "IQ2_S", "model-Refine", prior=meta,
                                       save_mode="separate", quality_mode=mode, protect_ara=True)
            for invalid in ("--replace-approved","--fresh-measurements","--bpw"):
                with self.assertRaises(ValueError):
                    q._dispatch(args[:2]+[invalid]+args[2:])
        self.assertEqual(q.output_name("demo-HQ", "refine"), "demo-Refine")

    def test_protection_resume_pins_the_actual_ara_plan(self):
        with job_fixture() as (outer, _):
            args = ["--quality", "refine16", "--protect-ara", "a"*32, "b"*64, "out"]
            job = resume.Job("d"*32, args)
            layers = [{"slot":0} for _ in range(60)]
            layers[34] = dict(slot=-1, mode="attn")
            layers[42] = dict(slot=1, mode="mlp")
            layers[53] = dict(slot=2, mode="both")
            path = outer.path("layerwise-ara.json")
            plan = dict(trial=96, export_kind="merged", plan=dict(stage=4, layers=layers))
            path.write_text(json.dumps(plan))
            o, down = "self_attn.o_proj.weight", "mlp.down_proj.weight"
            expected = {(34,o), (42,down), (53,o), (53,down)}
            entries = {f"{groups.PREFIX}layers.{i}.{name}" for i,name in expected}
            with self.assertRaises(ValueError):
                groups.bind_protection(job,outer.folder,set(),True)
            groups.bind_protection(job,outer.folder,entries,True)
            job.bind("output","IQ2_S","out","source","tokens",Path("work"),"allocator","a"*32)
            self.assertTrue(json.loads(job.path("card.json").read_bytes())["protect_ara"])
            restored = resume.Job(job.key)
            self.assertEqual(restored.state["args"],args)
            groups.bind_protection(restored,outer.folder,entries,True)
            self.assertEqual(ref._frozen(restored),expected)
            with self.assertRaises(ValueError):
                groups.bind_protection(restored,outer.folder,entries,False)
            layers[42] = dict(slot=0)
            path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                groups.bind_protection(restored,outer.folder,entries,True)
            layers[34] = dict(slot=1, mode="invalid")
            path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                groups.bind_protection(restored,outer.folder,entries,True)

    def test_gguf_roundtrip_keeps_only_trial_matrices_byte_identical(self):
        case = fixtures.CodeTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        gguf = case.gguf
        o, down = "self_attn.o_proj.weight", "mlp.down_proj.weight"
        frozen = {(i,o) for i in [34,35,36,*range(38,42),*range(43,53),54]} | {(42,down),(53,down)}
        with job_fixture() as (job, _):
            source, target = job.path("parent.gguf"), job.path("a.part")
            writer = gguf.GGUFWriter(source, "gemma4")
            paths, names, hdr = {}, {}, {}
            for i in range(60):
                paths[i] = {}
                for role, projection in groups._PROJECTIONS.items():
                    if role == "attn_v" and i%6 == 5:
                        continue
                    name = projection+".weight"
                    key = paths[i][name] = f"{groups.PREFIX}layers.{i}.{name}"
                    tensor = names[key] = f"blk.{i}.{role}.weight"
                    block = case.packed("IQ3_S", (1,256))
                    hdr[key] = dict(shape=block.shape)
                    writer.add_tensor(tensor,block.data.reshape(1,-1),raw_dtype=block.kind)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            def read(path):
                return {t.name: t.data.tobytes() for t in gguf.GGUFReader(path).tensors}
            original = read(source)
            def model(*args):
                tensors = {t.name: NS(tensor_type=t.tensor_type,n_elements=t.n_elements,
                                      data=t.data.copy(),data_offset=t.data_offset)
                           for t in gguf.GGUFReader(source).tensors}
                return NS(reader=NS(tensors=tensors,names=names),cfg=NS(vocab_size=41))
            def train(model, cache, job, schedule, shapes, **kw):
                self.assertEqual(len(shapes),390)
                params = {}
                for i,name,shape in shapes:
                    self.assertNotIn((i,name),frozen)
                    params.setdefault(i,{})[name] = torch.full(shape,1.02)
                return params, []
            job.state["ara_protection"] = dict(trial=96,matrices=sorted(frozen))
            with (patch.dict(sys.modules,dense31=NS(paths=paths.__getitem__,gguf=gguf,hdr=hdr)),
                  patch.object(ref,"TeacherCache"), patch.object(ref,"_model",side_effect=model),
                  patch.object(ref,"_train",side_effect=train)):
                ref._fit(job, source, target, {"rolling":True}, 0, .001)
                ref._verify_frozen(source,target,frozen)
                edited = read(target)
                same = {(i,n) for i,layer in paths.items() for n,key in layer.items()
                        if original[names[key]] == edited[names[key]]}
                self.assertEqual(same,frozen)
                self.assertEqual(original,read(source))
                with self.assertRaises(ValueError):
                    ref._verify_frozen(source,target,{(34,down)})

    def test_frozen_gains_are_absent_during_cpu_backprop(self):
        with job_fixture() as (job,schedule), decoder() as (model,shapes):
            exclude = {(1, "mlp.down_proj.weight"), (0, "self_attn.o_proj.weight")}
            shapes = [s for s in shapes if s[:2] not in exclude]
            model.defer_teacher = True
            model.reader.paged_head = lambda key, teacher: model.head
            cache = TeacherCache(job, schedule, 41)
            params, _ = scale._train(model, cache, job, schedule, shapes, segment=(0,2,.001))
            for i, name in exclude:
                self.assertNotIn(name, params[i])
                self.assertTrue(any((p != 1).any() for p in params[i].values()))

    def test_strict_scores_and_early_stop(self):
        rank = ref._rank(quality(.4))
        better = ref._rank(quality(.3))
        self.assertTrue(ref.better(better,rank))
        for i in range(1,5):
            candidate = list(better)
            candidate[i] = rank[i]+.00001
            self.assertFalse(ref.better(candidate,rank))
        self.assertFalse(ref.better(rank,rank))
        self.assertTrue(ref._policy([dict(accepted=False)]*4)[0])
        self.assertFalse(ref._policy([dict(accepted=False)]*3)[0])

    def test_paged_head_matches_resident(self):
        with job_fixture() as (job,_):
            x = torch.randn(4160,16).bfloat16()
            path = job.path("head")
            path.write_bytes(b"hdr"+x.view(torch.uint8).numpy().tobytes())
            entry = NS(shape=x.shape, offset=3, reader=lambda:path.open("rb"))
            def pair(*args, rows, **kw):
                return None, x[rows[0]:sum(rows)]
            reader = NS(store=NS(entries={"k":entry}), pair=pair)
            ids = torch.tensor([[4095, 4096, 4096, 2]])
            for teacher in (True, False):
                head = ref._PagedEmbedding(reader, "k", teacher)
                self.assertTrue(torch.equal(head[ids],x[ids]))
                self.assertTrue(torch.equal(torch.cat(list(head.split(1000))),x))

    def test_reusable_cache_incomplete_or_corrupt_and_other_teacher(self):
        with job_fixture() as (job,schedule):
            root = job.folder / "reusable"
            cache = TeacherCache(job,schedule,41).reuse_across_jobs(root)
            data = torch.randn(8,41).bfloat16()
            write = cache.writer([0,1], pieces=True)
            write(data[:4].float())
            self.assertIsNone(cache.read([0,1]))
            write(data[4:].float())
            for signature,hit in [("new",False),("BF16",True)]:
                job.state.pop("scale_teacher",None)
                job.state["identity"]["signature"] = signature
                again = TeacherCache(job,schedule,41).reuse_across_jobs(root)
                if hit:
                    self.assertTrue(torch.equal(again.read([0,1]),data))
                else:
                    self.assertIsNone(again.read([0,1]))
            with again.path.open("r+b") as f:
                f.write(b"bad")
            self.assertIsNone(again.read([0,1]))

    def test_segment_restores_and_ssd_matches_ram(self):
        with job_fixture() as (job,schedule), decoder() as (model,shapes):
            cache = TeacherCache(job,schedule,41).reuse_across_jobs(job.folder/"reuse")
            model.spill_file = job.path("residuals.bin")
            model.defer_teacher = True
            model.reader.paged_head = lambda key,teacher: model.head
            original = scale._checkpoint
            def pause(*args):
                original(*args)
                raise KeyboardInterrupt
            with (patch.object(scale, "host_room", return_value=0),
                  patch.object(scale, "_checkpoint", side_effect=pause),self.assertRaises(KeyboardInterrupt)):
                scale._train(model, cache, job, schedule, shapes, segment=(0,2,.001))
            resumed = resume.Job(job.key)
            self.assertEqual(resumed.state["stage"],"refine 1/32")
            cache = TeacherCache(resumed,schedule,41).reuse_across_jobs(job.folder/"reuse")
            with patch.object(scale,"host_room",return_value=0):
                ssd, history = scale._train(model,cache,resumed,schedule,shapes,segment=(0,2,.001))
            self.assertTrue(all(h["residuals"]=="ssd" for h in history))
            self.assertEqual(model.spill_file.stat().st_size,0)
            resumed.state.pop("scale_progress")
            with patch.object(scale,"host_room",return_value=1<<40):
                ram, history = scale._train(model,cache,resumed,schedule,shapes,segment=(0,2,.001))
            self.assertTrue(all(h["cache_hit"] for h in history))
            self.assertTrue(all(h["kl_scope"] == "calibration_pre_update" for h in history))
            self.assertEqual([h["global_step"] for h in history], [1, 2])
            for layer in ram:
                for name,p in ram[layer].items():
                    self.assertTrue(torch.equal(p,ssd[layer][name]))

    def test_neighborhoods_preserve_bytes_and_reduce_weighted_error(self):
        case = fixtures.CodeTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        for kind in sorted(ref.VECTOR_KINDS):
            block = case.packed(kind, (16,512))
            raw = block.data.copy()
            old = block.decode()
            target = codes.expand(block,torch.device("cpu"))[:,1].reshape_as(old)
            power = torch.linspace(.25,2.,512)
            for start,data,changed,examined in ref._adjust(block,target,power):
                block.data[start:start+len(data)] = data
            self.assertGreater(changed,0,kind)
            self.assertLessEqual(examined,old.numel()//codes.SPECS[kind][1]//16)
            self.assertLess(float(((block.decode()-target).square()*power).sum()),
                            float(((old-target).square()*power).sum()))
            self.assertEqual(raw.nbytes, block.data.nbytes)

    def test_projection_input_statistics_and_patched_offsets(self):
        case = fixtures.CodeTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        block = case.packed("IQ2_S",(128,512))
        teacher = codes.expand(block,torch.device("cpu"))[:,1].reshape(*block.shape)
        with job_fixture() as (job,_), decoder() as (model,_):
            key = "model.layers.1.mlp.down_proj.weight"
            model.reader.tensors[key].data_offset=6
            parent = job.path("parent")
            dest = job.path("codes.part")
            parent.write_bytes(b"header"+block.data.tobytes()+b"trailer")
            digest=hashlib.sha256(parent.read_bytes()).digest()
            d=sys.modules["dense31"]
            read = d.read
            with (patch.object(d, "read", side_effect=lambda k,*a:teacher if k==key else read(k)),
                  patch.object(ref, "_packed", return_value=[(1,"mlp.down_proj.weight",block)])):
                changes=ref._codes(model,parent,dest,[0,1],[1])
            self.assertGreater(changes[0]["changed"],0)
            self.assertEqual(dest.read_bytes()[:6],b"header")
            self.assertEqual(dest.read_bytes()[-7:],b"trailer")
            self.assertEqual(parent.stat().st_size,dest.stat().st_size)
            self.assertEqual(hashlib.sha256(parent.read_bytes()).digest(),digest)

    def test_new_iq_proposal_uses_complete_batch_and_top_eighth(self):
        case = fixtures.CodeTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        block = case.packed("IQ2_S",(128,512))
        teacher = codes.expand(block,torch.device("cpu"))[:,1].reshape(*block.shape)
        with job_fixture() as (job,_), decoder() as (model,_), patch("builtins.print"):
            model.refine_steps = 8
            model.training = tuple(np.tile(a,(125,1)) for a in model.training)
            name = "mlp.down_proj.weight"
            key = "model.layers.1."+name
            model.reader.tensors[key].data_offset=6
            parent = job.path("parent")
            parent.write_bytes(b"header"+block.data.tobytes()+b"trailer")
            original = parent.read_bytes()
            d = sys.modules["dense31"]
            read = d.read
            rows = list(range(500))
            schedule = dict(batches=[rows]*8, iq_batches=[rows]*8, updates_per_step=1)
            quality_data = dict(layers=[dict(selection_hidden_state_nmse=x) for x in (.1,.4)])
            frozen_name = "self_attn.o_proj.weight"
            job.state["ara_protection"] = dict(trial=96, matrices=[[1,frozen_name]])
            # Both projections are in the same selected layer. Only Down can be repacked.
            matrices = [(1,frozen_name,block),(1,name,block)]
            with (patch.object(d,"read",side_effect=lambda k,*a:teacher if k==key else read(k)),
                  patch.object(ref,"_model",return_value=model),
                  patch.object(ref,"_packed",side_effect=lambda reader:iter(matrices))):
                dest = ref._proposal(job,parent,schedule,4,quality_data)
                self.assertEqual(ref._proposal(job,parent,schedule,4,quality_data),dest)
            self.assertEqual(parent.read_bytes(),original)
            self.assertEqual(dest.stat().st_size,len(original))
            self.assertNotIn("iq_progress",job.state)
            row, = job.state["code_stats"]
            self.assertEqual(row["matrix"],name)
            self.assertEqual((row["windows"],row["tokens"]),(500,8000))
            self.assertEqual(row["examined"],128*512//8//8)
            self.assertGreater(row["changed"],0)

    def test_legacy_iq2_requires_exact_plan(self):
        import ast
        from collections import Counter
        from heretic.quant_budget import gguf_profile
        import math, os
        path = q.TOOLS / "export31.py"
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=="inspect"]
        kinds = NS(F32=NS(name="F32"))
        iq = NS(name="IQ2_S")
        tensors = [NS(name="token_embd.weight" if not i else f"blk.0.m{i}",
                     tensor_type=iq,n_elements=32,n_bytes=11) for i in range(411)]
        tensors.extend(NS(name=f"aux.{i}",tensor_type=kinds.F32,n_elements=0,n_bytes=0) for i in range(422))
        reader=NS(tensors=tensors, fields={"general.file_type":NS(contents=lambda:28)})
        plan={t.name:t.tensor_type.name for t in tensors[:411]}
        ns=dict(Q=kinds,gguf=NS(GGUFReader=lambda _:reader,LlamaFileType=NS(MOSTLY_IQ2_S=28)),
                MODELSIZE=411*32,MATRIXSIZE=411*32,RCO=q.RCO,TARGETS=q.TARGETS,
                Counter=Counter,gguf_profile=gguf_profile,math=math,os=os)
        exec(compile(tree,str(path),"exec"),ns)
        self.assertEqual(ns["inspect"](path,"IQ2_S",existing_plan=plan)["plan"],plan)
        for name,layout in [("IQ2_S",None),("IQ2_S",{}),("IQ2_M",plan)]:
            with self.assertRaises(ValueError):
                ns["inspect"](path,name,existing_plan=layout)

    def test_best_slot_survives_pause_and_report_can_veto(self):
        for veto, no_gain in ((True,False),(False,False),(True,True)):
            with job_fixture() as (job,schedule):
                path=job.path("original.gguf")
                path.write_bytes(b"origin")
                prior=dict(id="x",sha256=hashlib.sha256(b"origin").hexdigest(),target_bpw=2.75,
                           profile="IQ2_S",plan={},actual_bpw=2.75)
                export=NS(inspect=lambda *a,**kw:dict(prior))
                job.state["scale_teacher"]={"signature":"teacher"}
                count=[]
                def fit(job, source, dest, schedule, start, rate):
                    if start==4 and not count:
                        count.append(start)
                        raise KeyboardInterrupt
                    a=bytes([start])*6
                    dest.write_bytes(a)
                    return [dict(cache_hit=True,tokens=16)],hashlib.sha256(a).hexdigest()
                def publish(src, dest, profile, result):
                    data=src.read()
                    dest.write_bytes(data)
                    result["sha256"]=hashlib.sha256(data).hexdigest()
                target=job.path("publish.part")
                measured=[(quality(.4),0.),(quality(.5 if no_gain else .3,.5 if veto else .3),0.)]+[(quality(.5),0.)]*5
                with (patch.dict(sys.modules,export31=export),patch.object(q,"resolve_model",return_value=(path,prior)),
                      patch.object(ref,"_measure",side_effect=measured),
                      patch.object(ref,"kl_schedule",return_value=dict(sha256="s")),
                      patch.object(ref,"_fit",side_effect=fit),
                      patch.object(ref,"_proposal",side_effect=lambda job,p,*a:p),
                      patch.object(ref,"_publish_bytes",side_effect=publish)):
                    with self.assertRaises(KeyboardInterrupt):
                        ref.refine(job,prior,target)
                    result=ref.refine(resume.Job(job.key),prior,target)
                self.assertEqual(path.read_bytes(),b"origin")
                # Even a veto leaves the actual GGUF staged for the user.
                if no_gain:
                    self.assertEqual(result["refinement"]["selected"],result["refinement"]["history"][-1]["tag"])
                    self.assertEqual(target.read_bytes(),bytes([12])*6)
                else:
                    self.assertEqual(target.read_bytes(),bytes(6))
                self.assertTrue(result["refinement"]["stopped_early"])
                self.assertEqual(result["refinement"]["passed"],not veto)
                self.assertEqual(result["refinement"]["published"],not veto)
