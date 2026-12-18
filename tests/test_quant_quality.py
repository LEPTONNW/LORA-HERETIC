# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small synthetic CPU tests. No checkpoints, GPUs or user datasets."""
import json
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from heretic import quant_joint as joint
from heretic import quant_search as search
from heretic import quantization as q
if __package__:
    from .test_iq2_profiles import synthetic_allocator
else:
    from test_iq2_profiles import synthetic_allocator


class JointTests(TestCase):
    def test_real_ggml_round_trip_for_both_lattices(self):
        root = q.TOOLS.parent / "llama.cpp-b12977" / "gguf-py"
        if not (root/"gguf").is_dir():
            self.skipTest("Install the project's GGUF tools first")
        with patch.object(sys, "path", [str(root), *sys.path]):
            import gguf
        nv = ModuleType("nv31")
        nv.torch, nv.gguf, nv.dev = torch, gguf, "cpu"
        stubs = dict(nv31=nv, native31=SimpleNamespace(EXTRA=(), candidate=None),
                     quality_data31=SimpleNamespace(SAMPLES=8, SAMPLES_PER_WINDOW=4, DEV_SAMPLES=4, GSQ_STEPS=32, SEED=1))
        # Restore just the stubs. Restoring all of sys.modules drops lazily
        # imported torch registries without unloading their native operators.
        for name in (*stubs, "iq31"):
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
        sys.modules.update(stubs)
        with torch.random.fork_rng(devices=[]):
            iq = SimpleNamespace(**runpy.run_path(str(q.TOOLS/"iq31.py")))
            sys.modules["iq31"] = iq
            torch.manual_seed(7)
            for bits, width, kind in [(2,8,gguf.GGMLQuantizationType.IQ2_S),
                                      (3,4,gguf.GGMLQuantizationType.IQ3_S)]:
                cls = gguf.quants.IQ2_S if bits == 2 else gguf.quants.IQ3_S
                cls.init_grid()
                grid = torch.tensor(cls.grid.reshape(cls.grid_shape))/(8 if bits == 2 else 1)
                nv.tables = lambda bits: (grid, None)
                joint._neighbours.cache_clear()
                self.addCleanup(joint._neighbours.cache_clear)
                n = 1024//width
                base = torch.randint(len(grid), (n,), dtype=torch.int32)
                base |= torch.randint(1<<width, (n,), dtype=torch.int32) << 10
                pair = torch.stack((base, base ^ 1024), 1)
                scale = torch.full((4,), .03125)
                sub = torch.randint(16, (4,16 if bits==2 else 8), dtype=torch.uint8)
                codes = joint.expand_codes(pair, joint._neighbours(bits)[1], 8)
                self.assertTrue((codes.sort(1).values.diff(dim=1) != 0).all())
                values = joint.vectors(grid, codes, sub, scale)
                original = values[:,0].reshape(2,512)
                w = original*1.08
                w[:,::width] *= -1
                nv.initial = lambda *args: (original, None, pair.clone(), scale, sub)
                h, z = torch.ones(512), torch.randn(24,512)*.05
                for count, limit in ((4,0), (4,32), (5,64), (6,96), (8,64)):
                    policy = dict(choices=count, steps=limit, expired=lambda: True)
                    y, raw, stats, it = joint.encode(w,h,z,bits,policy)
                    decoded = torch.tensor(gguf.dequantize(raw.numpy(), kind)).view_as(y)
                    torch.testing.assert_close(decoded,y,rtol=2e-6,atol=1e-8)
                    self.assertEqual(it, 16 if limit else 0)
                    if limit:
                        self.assertLess(float(stats[1]),float(stats[0]))
                    else:
                        torch.testing.assert_close(y,original)

    def test_scale_updates_and_guard(self):
        values = torch.ones(32,4,8)
        w = torch.ones(1,256)*1.08
        h, z = torch.ones(256), torch.zeros(3,256)
        qhat, _, scales, stats, it = joint.optimize(w,h,z,values,torch.ones(1),192,patience=1)
        self.assertTrue(1. < float(scales[0]) <= 1.15)
        self.assertLess(it,192)
        self.assertLess(float(stats[1]),float(stats[0]))
        self.assertLess(float((qhat-w).abs().max()),.02)


class SearchTests(TestCase):
    def test_transport_and_hard_budget_each_iteration(self):
        logits = torch.tensor([[.2,.3],[.4,.1]],dtype=torch.float64)
        costs = torch.tensor([[1.,3.],[2.,5.]],dtype=torch.float64)
        p = logits.softmax(1)
        normal = p*(costs-(p*costs).sum(1,keepdim=True))
        moment = search.transport(costs, logits, costs)
        self.assertAlmostEqual(float((moment*normal).sum()),0.,places=10)
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            rows = json.loads((Path(tmp)/"sensitivity.json").read_text())
            config = dict(records=rows,weights=[1.]*411,steps=6,round_no=0,expired=lambda:False)
            result = solve("IQ2_M",2.9,search=config)
            reference = solve("IQ2_S",2.9,search=config)
            self.assertEqual(len(result["objectives"]),6)
            self.assertFalse((Path(tmp)/"plan-IQ2_M.json").exists())
            for name in ("best","initial","checkpoint"):
                if result[name] is None:
                    continue
                self.assertEqual(result[name]["bytes"],result["initial"]["bytes"])
                self.assertEqual(result[name]["profile"], "IQ2_M")
                self.assertEqual(result[name]["plan"], reference[name]["plan"])
            schedule = search.tiers(rows, search.MODES["high"]["steps"])
            self.assertEqual(set(schedule.values()),{32,64,128,256})

    def test_balanced_priorities_follow_layout_and_allow_safe_reuse(self):
        rows = [dict(name=str(i), layer=i, influence=1., types={
            fmt:dict(nmse=.1, validation=err) for fmt, err in (
                ("IQ2_S", i), ("IQ3_S", 20-i), ("Q5_0", .1))}) for i in range(11)]
        plan = {r["name"]: "IQ3_S" for r in rows}
        plan["10"] = "Q5_0"
        engine = search.Search("balanced", 0, rows, {}, None, clock=lambda:0)
        engine.prepare_layout(plan)
        self.assertNotIn("10", engine.schedule)
        self.assertEqual([(engine.policy(str(i))["choices"], engine.schedule[str(i)])
                          for i in (0, 1, 3, 7)], [(6,96), (5,64), (4,32), (4,16)])
        engine.winning_schedule = engine.schedule
        engine.prepare_layout({**plan, "0":"IQ2_S"})
        self.assertIn("1", engine.reencode)
        self.assertNotIn("8", engine.reencode)
        cfg = engine.config
        self.assertEqual((cfg["iterations"],cfg["feedback"],cfg["proposals"]), (96,24,7))
        layers = [dict(selection_hidden_state_nmse=0. if i < 8 else .3) for i in range(10)]
        self.assertEqual(search.sensitive_blocks(rows, plan, layers, 2), [0,8])

    def test_balanced_score_only_uses_selection_and_checks_p95(self):
        from heretic.quant_selection import selection_key
        def quality(kl, p95):
            return dict(layers=[dict(selection_hidden_state_nmse=.22)],metrics={"kl_p95":-1},
                        selection=dict(metrics=dict(kl_divergence=kl,kl_p95=p95,vocabulary=262144,
                            kl_direction="source || gguf",unit="nats",positions=10,top1_matches=8,
                            top1_agreement_pct=80.)))
        a, b = quality(.1,1.), quality(.11,.4)
        self.assertLess(selection_key(a),selection_key(b))
        self.assertGreater(selection_key(a,balanced=True),selection_key(b,balanced=True))
        with self.assertRaises(ValueError):
            selection_key(quality(.1,float("nan")), balanced=True)

    def test_balanced_resume_after_encoding_and_joint_interrupts(self):
        self._candidate_loop(["rco", "block_joint"], "balanced")

    def test_kl_feedback_and_deadline(self):
        rows = [dict(name="m",layer=0,influence=1.,types={
            "IQ2_S":dict(validation=.2,nmse=.3), "IQ3_S":dict(validation=.1,nmse=.1)})]
        history = [dict(rank=(.1,),plan={"m":"IQ3_S"},drift=[.4])]
        before = search.feedback_weights(rows,history,1)
        history.append(dict(rank=(.3,),plan={"m":"IQ2_S"},drift=[.4]))
        self.assertGreater(search.feedback_weights(rows,history,1)[0],before[0])
        layout = dict(profile="IQ2_S",target=2.75,objective=1.,plan={"m":"IQ2_S"})
        def solve(*args,**kwargs):
            return dict(initial=layout,best=layout,checkpoint=None,steps=1,objectives=[1.])
        plan = search.Search("high",0,rows,layout,solve,clock=lambda:21001)
        self.assertEqual(plan.cutoff, 21000)
        self.assertEqual(search.Search("balanced",0,rows,layout,solve).cutoff, 15600)
        self.assertEqual(search.Search("high",0,rows,layout,solve,seconds=28800).cutoff, 13800)
        self.assertEqual(list(plan.propose()),[("joint_gsq",layout)])
        self.assertEqual(plan.done,"time_budget")
        self.assertTrue(plan.policy("m")["expired"]())

    def test_candidate_loop_keeps_best_file_and_excludes_report_from_feedback(self):
        self._candidate_loop([])

    def test_resume_keeps_incumbent_and_does_not_repeat_completed_candidates(self):
        self._candidate_loop(["rco", "block_joint"])

    def _candidate_loop(self, interruptions, mode="high"):
        import time
        from heretic import quant_resume
        resume = bool(interruptions)
        completed = []
        from heretic import quant_report, quant_selection, quant_block

        def layout(fmt):
            return dict(profile="IQ2_S", target=2.75, plan={"m":fmt}, bytes=20, objective=1.)

        formats = ["IQ2_S","IQ3_S","Q4_0","Q5_0"]
        row = dict(name="m",layer=0,influence=1.,
                   types={v:dict(nmse=.1,validation=.5/(i+1)) for i,v in enumerate(formats)})
        updates, handles, reused, caches = [], [], [], []
        scores = {"initial_dp":.01,"joint_gsq":.4,"rco":.2,"development":.6,"kl_01":.1,"block_joint":.3}

        def solve(profile,target,*,search):
            updates.append(search["weights"])
            fmt = "Q5_0" if search["round_no"] else "IQ3_S"
            return dict(initial=layout("IQ2_S"),best=layout(fmt),checkpoint=None,
                        steps=2,objectives=[.4,.2])

        def write(handle,profile,name,*,plan,reuse,tuning,**kwargs):
            if reuse:
                reuse.seek(0)
                reused.append(reuse.read())
            handles.append(handle)
            self.assertLessEqual(sum(not f.closed for f in handles),2)
            tag = "control" if tuning.raw else plan["plan"]["m"]
            handle.write(tag.encode())
            handle.flush()
            return dict(plan=plan["plan"],types={},actual_bpw=2.75,target_bpw=2.75)

        def quality(handle,*,label,reference):
            if interruptions and interruptions[0] == label:
                interruptions.pop(0)
                raise KeyboardInterrupt
            completed.append(label)
            caches.append(reference)
            return dict(metrics=dict(kl_divergence=1-scores[label]),
                        layers=[{"selection_hidden_state_nmse":.5}],
                        selection=dict(token_ids_sha256="same",metrics=dict(
                            positions=100, top1_matches=80, top1_agreement_pct=80.,
                            kl_divergence=scores[label], kl_p95=scores[label]*2, vocabulary=262144,
                            kl_direction="source || gguf",unit="nats")))

        def refine(scratch, **kwargs):
            if mode == "balanced":
                self.assertEqual(kwargs["selected"], [0])
            scratch.seek(0)
            self.assertEqual(scratch.read(), b"Q5_0")
            scratch.seek(0)
            scratch.write(b"other")
            return dict(layers=[dict(accepted=True)])

        def publish(handle,*args):
            handle.seek(0)
            self.assertEqual(handle.read(),b"Q5_0")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(layout("IQ2_S"),alternative=layout("Q4_0"),rco_steps=120)
            (root/"plan-IQ2_S.json").write_text(json.dumps(plan))
            (root/"sensitivity.json").write_text(json.dumps([row]))
            (root/"capture.json").write_text("{}")
            stubs = dict(dense31=SimpleNamespace(work=root),allocate31=SimpleNamespace(solve=solve),
                         export31=SimpleNamespace(write_candidate=write),
                         quality_data31=SimpleNamespace(GSQ_STEPS=32,REFIT_STEPS=48))
            with (patch.dict(sys.modules,stubs), patch.object(q,"current_plan",return_value=True),
                  patch.object(quant_selection,"_publish_bytes",publish),
                  patch.object(quant_block, "refine_blocks", refine),
                  patch("heretic.quant_kl.refine", return_value=(None, {}, {"selected":False})),
                  patch.object(quant_report,"quality_report",quality)):
                def run():
                    return quant_selection.choose(root/"tmp","IQ2_S","test",root,
                                                  quality_mode=mode,started=time.monotonic())
                if resume:
                    with patch.object(quant_resume, "HOME", root.resolve()/"jobs"):
                        args = ["--quality",mode,"models","IQ2_S","test"]
                        while interruptions:
                            with self.assertRaises(KeyboardInterrupt), quant_resume.session(args):
                                job = quant_resume.active
                                job.bind("models","IQ2_S","test","sig","tok",root,"alloc",None)
                                run()
                            args = ["--resume",job.key]
                            self.assertEqual(quant_resume.pending()[0]["quality"], mode)
                        with quant_resume.session(args):
                            result = run()
                else:
                    result = run()
            self.assertTrue(all(f.closed for f in handles))
            self.assertEqual(completed,list(scores))
            if not resume:
                self.assertTrue(all(c is caches[0] for c in caches))
                self.assertEqual(reused,[b"IQ2_S",b"IQ3_S",b"IQ3_S"])
            self.assertNotEqual(updates[0],updates[1])
            record = result["plan_selection"]
            self.assertEqual(record["selected"],"kl_01")
            if mode == "balanced":
                self.assertNotIn("kl_optimization", result)
                self.assertEqual(record["search"]["kl_backward"], "off")
                self.assertEqual(record["order"][0],"selection_score_asc")
                self.assertEqual(record["score_weights"]["kl_p95"],.05)
            self.assertFalse(result["block_refinement"]["selected"])
            self.assertEqual([c["tag"] for c in record["candidates"]],list(scores))
            self.assertFalse(record["candidates"][0]["eligible"])
            self.assertEqual(record["search"]["stop"],"no_distinct_assignment")

    def test_quality_cli_passes_mode_to_export_and_rebuild(self):
        from contextlib import nullcontext
        with (patch.object(q,"lease",nullcontext),patch("threading.Thread"),
              patch.object(q,"resolve_model",side_effect=AssertionError("unexpected catalog access")),
              patch.object(q,"run") as run,patch("heretic.quant_repair.rebuild") as rebuild):
            with patch.object(sys,"argv",["q","--quality","high","output","IQ2_S","test"]):
                q.main()
            self.assertEqual(run.call_args.kwargs["quality_mode"],"high")
            with patch.object(sys,"argv",["q","--quality","balanced","--replace-approved","id","hash","new"]):
                q.main()
            self.assertEqual(rebuild.call_args.kwargs["quality_mode"],"balanced")
            with patch.object(sys,"argv",["q","--quality","unknown"]):
                with self.assertRaises(ValueError):
                    q.main()


class ReferenceTests(TestCase):
    def test_answer_only_cache_preserves_scores_and_invalidates_on_source_change(self):
        import numpy as np
        from heretic import quant_report

        calls = []
        hidden = torch.tensor([[1.,.5],[.5,-1.],[-.5,1.],[.5,.25]],dtype=torch.bfloat16)
        store = SimpleNamespace(signature="a", entries={"embed_tokens.weight":SimpleNamespace(
            shape=(4,2),file=Path("mock"))})

        class Weights:
            def __init__(self,*args):
                self.store = store
                self.sums = np.ones((61,4))

            def pair(self, key, layer, **kwargs):
                if key == "embed_tokens.weight":
                    return hidden, hidden*.875
                if key == "norm.weight":
                    return torch.ones(2), torch.ones(2)
                return 1., .99

            def begin(self):
                pass

            def end(self, *args):
                pass

            def report(self, i):
                return dict(layer=i)

        class Block:
            def __init__(self, *args):
                pass

            def load_state_dict(self, state, **kwargs):
                self.gain = state["gain"]

            def eval(self):
                pass

            def __call__(self, x, **kwargs):
                calls.append(self.gain)
                return x*self.gain

        class Norm(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.register_buffer("weight", torch.ones(2))

            def forward(self, value):
                return value*self.weight

        def examples():
            return (torch.tensor([[0,1],[2,3]]), torch.tensor([[True,False],[True,False]]),
                    torch.tensor([False,True]),torch.tensor([True,True]),["sample","sample"],
                    dict(selection="mock_sel",report="mock_report"))

        config = SimpleNamespace(hidden_size=2,sliding_window=4,num_kv_shared_layers=0,
                                 layer_types=["test"]*60,rms_norm_eps=1e-6,final_logit_softcapping=0)
        config_path = SimpleNamespace(read_bytes=lambda:b'{"text_config":{}}')
        from unittest.mock import MagicMock
        cfg = MagicMock()
        cfg.__truediv__.return_value = config_path
        modules = dict(
            dense31=SimpleNamespace(store=store,cfg=cfg,json=json,pre="",bf=torch.bfloat16,
                                    paths=lambda i:dict(gain="gain")),
            capture_dense31=SimpleNamespace(
                Gemma4RMSNorm=Norm,Gemma4TextConfig=lambda:config,Gemma4TextDecoderLayer=Block,
                Gemma4TextRotaryEmbedding=lambda config, **kw:lambda *args:None, KVSharingDict=lambda *a:{}),
            quality_data31=SimpleNamespace(SELECTION=[("sample",)],REPORT=[("sample",)]))
        cache = {}
        with (patch.dict(sys.modules,modules), patch.object(torch.cuda,"is_available",return_value=False),
              patch.object(quant_report,"_Weights",Weights), patch.object(quant_report,"_examples",examples),
              patch("builtins.print")):
            first = quant_report.quality_report(None,reference=cache)
            self.assertEqual(len(calls),120)
            second = quant_report.quality_report(None,reference=cache)
            self.assertEqual(len(calls),180)
            self.assertEqual(first["selection"],second["selection"])
            self.assertEqual(first["metrics"],second["metrics"])
            self.assertEqual(first["layers"],second["layers"])
            store.signature = "b"
            quant_report.quality_report(None,reference=cache)
            self.assertEqual(len(calls),300)
            with (patch.dict("os.environ", HERETIC_GSQ_ALIGNED="1"),
                  patch.object(quant_report, "_sets", return_value=([("sample",)], [("sample",)])),
                  patch.object(modules["capture_dense31"], "Gemma4TextRotaryEmbedding",
                               lambda *a, **kw: lambda x, p, t: (p, p))):
                trimmed = quant_report.quality_report(None)
                self.assertEqual(trimmed["selection"]["metrics"], first["selection"]["metrics"])
                self.assertEqual(trimmed["metrics"], first["metrics"])
                self.assertEqual(trimmed["layers"], first["layers"])
                self.assertEqual(trimmed["selection"]["by_group"]["sample"], first["selection"]["metrics"])
