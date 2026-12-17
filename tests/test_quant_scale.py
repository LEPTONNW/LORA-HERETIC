# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic CPU fixtures only. No user models or calibration documents."""
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from heretic import quant_calibration as cal, quant_kl as kl, quant_resume as resume
from heretic import quant_scale as scale, quant_repair as repair
from heretic.quant_teacher import TeacherCache, required_bytes


@contextmanager
def job_fixture():
    with TemporaryDirectory() as temp, patch.object(resume, "HOME", Path(temp).resolve()):
        job = resume.Job("c"*32, ["--quality", "high"])
        cal.enable_for_new_job(job, "high", None)
        job.bind("output", "IQ2_S", "test", "BF16", "tokenizer", Path("test"), "allocator", None)
        job.state.update(digest="joint", kl_calibration=dict(sha256="ids", tokens_per_window=16, tokens=64))
        yield job, dict(sha256="ids", batches=[[0, 1], [2, 3]], position_stride=4, chat_positions=[0,1,4,8])


@contextmanager
def decoder():
    from transformers.models.gemma4 import modeling_gemma4 as gm
    if __package__:
        from .test_quant_block import miniature
    else:
        from test_quant_block import miniature
    torch.manual_seed(66)
    cfg = miniature()
    cfg.vocab_size = 41
    cfg.final_logit_softcapping = 30.
    paths, weights, shapes = {}, {}, []
    for i in range(2):
        state = gm.Gemma4TextDecoderLayer(cfg, i).eval().bfloat16().state_dict()
        paths[i] = {k:f"model.layers.{i}.{k}" for k in state}
        for k,v in state.items():
            weights[paths[i][k]] = v
            if k in scale.NAMES.values():
                shapes.append((i,k,(v.shape[0],v.shape[1]//32)))
    d = NS(bf=torch.bfloat16, dev="cpu", pre="model.", cfg=MagicMock(),
           hdr={k: {"shape": v.shape} for k,v in weights.items()},
           paths=paths.__getitem__, read=lambda k: weights[k] if k in weights else torch.ones(128),
           json=NS(loads=lambda _: {"text_config": {}}))
    head = (torch.randn(41,128)*.1).bfloat16()
    tensors = {k:NS(data=v+torch.randn_like(v)*.004, n_elements=v.numel(), tensor_type=None)
               for k,v in weights.items()}
    reader = NS(pair=lambda *a, **kw: (head, head.clone()), names={k:k for k in weights}, tensors=tensors)
    training = (np.arange(64).reshape(4,16)%41, np.tile(np.arange(16)%8, (4,1)),
                np.tile(np.arange(16)//8, (4,1)))
    with (patch.dict(sys.modules, dense31=d, capture_dense31=gm),
          patch.object(gm, "Gemma4TextConfig", return_value=cfg),
          patch.object(repair, "_unpack", side_effect=lambda data,*a,**kw:data)):
        yield kl.ModelKL(reader, {}, training, stride=4, chat_positions=[0,1,4,8]), shapes


class ScaleTests(TestCase):
    def test_ink_checkpoint_wave_and_report_replay(self):
        import os
        metrics = dict(kl_divergence=.25, top1_agreement_pct=83.)
        baseline = dict(metrics=metrics, layers=[dict(hidden_state_nmse=.2), dict(hidden_state_nmse=.4)])
        history = [dict(tag="round-1-scale", report_metrics=metrics, report_mean_hidden_nmse=.1,
                        selection_metrics=dict(kl_divergence=999))]
        with patch.dict(os.environ, HERETIC_INK_PROGRESS="1"), patch.object(resume, "progress") as send:
            with job_fixture() as (job, _):
                send.reset_mock()
                job.save("refine 4/8", refine_initial=baseline, refine_history=history)
                send.assert_called_once_with(checkpoint=True)
                send.reset_mock()
                resume.Job(job.key)
                points = [event.kwargs["report"] for event in send.call_args_list]
                self.assertEqual([p["tag"] for p in points], ["baseline", "round-1-scale"])
                self.assertAlmostEqual(points[0]["nmse"], .3)
                self.assertEqual(points[1], dict(tag="round-1-scale", kl=.25, top1=83., nmse=.1))
                send.reset_mock()
                with patch.object(resume, "_json", side_effect=OSError("write failed")):
                    with self.assertRaises(OSError):
                        job.save("refine 5/8")
                send.assert_not_called()

    def test_layer_telemetry_is_independent_of_log_and_optimizer_cadence(self):
        for kind in ("BF16", "FWD", "BWD"):
            with patch.object(resume, "progress") as send, patch("builtins.print") as log, \
                    patch.object(scale.time, "monotonic", return_value=90.):
                notify = scale._layer_log(2, kind, 8, 16, 500, 8)
                for n in range(1, 61):
                    notify(n, 60)
            self.assertEqual(log.call_count, 7)
            self.assertEqual([call.kwargs for call in send.call_args_list], [
                dict(phase="Refine", done=1, total=8, detail=f"{kind} 9-16/500 · {n}/60")
                for n in range(1, 61)])

    def test_large_joint_cache_and_rebuild_match(self):
        outputs = []
        for full in (True,False):
            with job_fixture() as (job,schedule), decoder() as (model,shapes):
                schedule.update(rolling=True, cache_windows=3, batches=[[0,1,2,3]])
                job.state["full_joint_teacher"] = full
                cache = TeacherCache(job,schedule,41)
                self.assertEqual(cache.size,(4 if full else 3)*4*41*2)
                if full:
                    model.teacher_cache = cache
                    for batch in ([0,1,2], [3]):
                        model.prepare_batch(batch)
                with patch.object(model,"prepare_batch",wraps=model.prepare_batch) as calls:
                    params, history = scale._train(model,cache,job,schedule,shapes)
                self.assertEqual(calls.call_count,0 if full else 2)
                self.assertEqual(len(history),1)
                self.assertEqual(history[0]["tokens"],64)
                self.assertEqual(history[0]["positions"],16)
                self.assertEqual(history[0]["cache_hit"],full)
                outputs.append((params,history[0]["kl"]))
        torch.testing.assert_close(*outputs)

    def test_rco_same_assignments_weighted_by_chunk_positions(self):
        class Objective:
            def prepare_batch(self,batch):
                self.batch = batch
                return dict(windows=batch, tokens=len(batch)*1024, positions=len(batch)*64)
            def __call__(self, choice):
                mean = sum(self.batch)/len(self.batch)+choice[0]
                return mean,torch.tensor([mean],dtype=torch.float64)
        obj = Objective()
        rows = list(range(125))
        inputs = obj.prepare_batch(rows[:16])
        scores, stats = kl._chunked_draws(obj, [[0],[1],[1]],1,False,rows,16,inputs,1)
        self.assertEqual(inputs,dict(windows=rows,tokens=128000,positions=8000,chunks=8))
        self.assertEqual(stats["unique_draws"],2)
        for (value, gradient),expected in zip(scores,(62.,63.,63.),strict=True):
            self.assertAlmostEqual(value,expected)
            self.assertAlmostEqual(float(gradient[0]),expected)

    def test_output_patches_only_scale_bytes(self):
        raw = np.arange(68,dtype=np.uint8).reshape(1,2,34)
        raw[:,:,:2].view("<f2")[:] = .25
        src = b"header" + raw.tobytes() + b"tail"
        tensor = scale.Packed(raw, NS(name="Q8_0"), (1,64), 32)
        reader = NS(names={"key":"t"}, tensors={"t":NS(data_offset=6)})
        with (job_fixture() as (job,_), patch.dict(sys.modules,dense31=NS(paths=lambda _:{"q":"key"})),
              patch.object(scale,"_packed",return_value=[(0,"q",tensor)]),
              job.path("a.part").open("w+b") as parent, job.path("b.part").open("w+b") as scratch):
            parent.write(src)
            parent.flush()
            scale._apply(parent,scratch,reader,{0:{"q":torch.tensor([[1.,1.03125]])}})
            expected = bytearray(src)
            expected[40:42] = np.float16(.25*1.03125).tobytes()
            self.assertEqual(job.path("a.part").read_bytes(), src)
            self.assertEqual(job.path("b.part").read_bytes(), expected)

    def test_deferred_head_does_not_open_the_bf16_checkpoint(self):
        from heretic.quant_report import _Weights
        entry = NS(shape=(2, 8), dtype="BF16", reader=MagicMock(side_effect=AssertionError))
        head = np.arange(16, dtype=np.float32).reshape(2,8)
        kind = NS(name="F32")
        tensor = NS(tensor_type=kind, data=head, n_elements=16, n_bytes=head.nbytes)
        w = object.__new__(_Weights)
        w.device = torch.device("cpu")
        w.store, w.names, w.tensors = NS(entries={"input":entry}), {"input":"t"}, {"t":tensor}
        d = NS(gguf=NS(GGML_QUANT_SIZES=MagicMock()))
        d.gguf.GGML_QUANT_SIZES.__getitem__.return_value = (1,4)
        with patch.dict(sys.modules,dense31=d):
            ref, student = w.pair("input",60,measure=False,student_only=True)
        self.assertIsNone(ref)
        entry.reader.assert_not_called()
        torch.testing.assert_close(student, torch.from_numpy(head).bfloat16())

    def test_presets_and_bytes(self):
        for mode, pct in (("fast",None), ("balanced",None), ("high",None), ("high",10)):
            job = NS(state={})
            cal.enable_for_new_job(job, mode, pct)
            self.assertEqual("scale_kl_recipe" in job.state, mode == "high")
        old = NS(state=dict(identity={}))
        cal.enable_for_new_job(old, "high", None)
        self.assertNotIn("scale_kl_recipe", old.state)
        info = dict(recipe=cal.ALIGNED, mode="high", seed=cal.SEED, windows=cal.LAYOUTS[cal.ALIGNED],
                    tokens_per_window=1024, tokens=524288, sha256="mix",
                    chat_windows=[i for i in range(512) if i%2], chat_positions=cal.chat_positions())
        self.assertEqual(required_bytes(NS(state=dict(kl_calibration=info)), 262144), 16*2**30)

    def test_cache_exactness_identity_corruption_and_cleanup(self):
        with job_fixture() as (job,schedule):
            cache = TeacherCache(job,schedule,41)
            self.assertIsNone(cache.writer([0,2]))
            for indices in schedule["batches"]:
                x, h = torch.randn(8,32).bfloat16(), torch.randn(41,32).bfloat16()
                wanted = kl._distribution(x,h,30.,capture=cache.writer(indices))
                self.assertTrue(torch.equal(wanted,kl.normalize_logits(cache.read(indices).float())))
            with cache.path.open("r+b") as file:
                file.write(b"bad")
            self.assertIsNone(cache.read([0,1]))
            self.assertIsNotNone(cache.read([2,3]))
            with self.assertRaises(ValueError):
                TeacherCache(job,dict(schedule,chat_positions=[1,3,6,9]),41)
            with self.assertRaises(ValueError):
                cache.writer([0,1])(torch.rand(8,41))
            job.finish()
            self.assertEqual(cache.path.stat().st_size,0)

    def test_cached_teacher_end_to_end_resume_and_oom(self):
        with job_fixture() as (job,schedule), decoder() as (model,shapes):
            cache = TeacherCache(job,schedule,41)
            model.teacher_cache = cache
            for batch in schedule["batches"]:
                model.prepare_batch(batch)
                self.assertTrue(torch.equal(model.ref, kl.normalize_logits(cache.read(batch).float())))
            model.ref = None
            model.defer_teacher = True
            model.source_head = None
            original = scale._checkpoint
            def interrupt(*args):
                original(*args)
                raise KeyboardInterrupt

            def simulate(*args, **kwargs):
                if kwargs["width"] > 1:
                    raise RuntimeError("out of memory")
                return compute(*args, **kwargs)
            compute = scale.gradients
            with (patch.object(model, "prepare_batch", side_effect=AssertionError("recomputed")),
                  patch.object(scale,"gradients",side_effect=simulate),
                  patch.object(scale,"_checkpoint",side_effect=interrupt),
                  self.assertRaises(KeyboardInterrupt)):
                scale._train(model,cache,job,schedule,shapes)
            again = resume.Job(job.key)
            restored = TeacherCache(again,schedule,41)
            self.assertEqual(again.state["scale_progress"]["history"][0]["retries"],1)
            with patch.object(model,"prepare_batch",side_effect=AssertionError("recomputed")):
                params, history = scale._train(model,restored,again,schedule,shapes)
            self.assertEqual([row["step"] for row in history],[1,2])
            self.assertTrue(all(r["cache_hit"] and r["kl"]>0 for r in history))
            for i in range(2):
                self.assertTrue(all(torch.isfinite(p).all() for p in params[i].values()))
                self.assertTrue(any((p != 1).any() for p in params[i].values()))
            with restored.path.open("r+b") as f:
                f.seek(restored.size-4)
                f.write(b"oops")
            dense = sys.modules["dense31"]
            read = dense.read
            with (patch.object(model, "prepare_batch", wraps=model.prepare_batch) as regen,
                  patch.object(dense, "read", side_effect=lambda k,*a: model.head if k == "model.embed_tokens.weight" else read(k))):
                params2, hist2 = scale._train(model,cache,job,schedule,shapes)
            regen.assert_called_once_with([2,3])
            self.assertFalse(hist2[1]["cache_hit"])
            for i,name,_ in shapes:
                torch.testing.assert_close(params2[i][name],params[i][name])
