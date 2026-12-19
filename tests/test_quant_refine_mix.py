# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline checks with temporary optimizer slots, a toy decoder and generated inputs."""
from collections import Counter
import hashlib
import json
import sys
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_refine as ref, quant_resume as resume, quant_scale as scale
from heretic import quant_refine_mix as mix, quantization as q, quant_repair as repair
from heretic import quant_kl, quant_plus_mix, quant_sources
from heretic.quant_teacher import TeacherCache, required_bytes
if __package__:
    from .test_quant_scale import decoder, job_fixture
    from .test_quant_refine import quality
else:
    from test_quant_scale import decoder, job_fixture
    from test_quant_refine import quality


def metadata(steps, recipe=mix.ACCUMULATED):
    order = quant_plus_mix.schedule(mix.window_count(steps, recipe))
    return dict(recipe=recipe, sha256="mix", source_sha256="raw", languages=dict(Counter(order)), tokens=len(order)*1024,
                tokens_per_window=1024, sources=[], tasks={},
                windows=dict(Counter("code" if k in quant_sources.CODE else k for k in order)))


class MixTests(TestCase):
    def test_full_passes_and_distinct_slots(self):
        for mode, steps in mix.MODES.items():
            with job_fixture() as (job, _):
                info = metadata(steps)
                order = quant_plus_mix.schedule(steps*500)
                job.state.update(kl_calibration=info, refine_steps=steps)
                schedule = mix.schedule(info, steps)
                batches = schedule["batches"]
                self.assertEqual(schedule["version"], 8)
                self.assertEqual(schedule["updates_per_step"], 1)
                self.assertEqual(len(batches), steps)
                self.assertEqual(schedule["epochs"],1)
                self.assertEqual(info["tokens"], steps*512000)
                self.assertEqual(sorted(i for batch in batches for i in batch), list(range(steps*500)))
                self.assertEqual(info["windows"]["code"], steps*125)
                for batch, iq in zip(batches, schedule["iq_batches"], strict=True):
                    self.assertEqual(len(batch), 500)
                    self.assertEqual(sum(order[i] in quant_sources.CODE for i in batch),125)
                    self.assertEqual(len(set(iq)), 500)
                    self.assertEqual(iq, batch)
                    self.assertEqual({order[i] for i in iq}, set(order))
                    self.assertEqual(sum(order[i] in quant_sources.CODE for i in iq), 125)
                cache = TeacherCache(job, schedule, 262144)
                self.assertEqual(cache.size, required_bytes(job, 262144))
                self.assertEqual(cache.size, 4194304000)
                self.assertEqual(len(cache.batches), steps*4)
                self.assertEqual(schedule, mix.schedule(json.loads(json.dumps(info)), steps))
                args = ["--quality",mode,"a"*32,"b"*64,"model-"+mode.capitalize()]
                self.assertTrue(resume._resumable(args))
                self.assertEqual(q.output_name("model-Refine24", mode), args[-1])
                meta = dict(source="output", profile="IQ2_S")
                with (patch.object(repair, "_approved_pair", return_value=(None,None,meta)),
                      patch.object(repair, "_idle"), patch.object(q, "run", return_value=True) as run):
                    q._dispatch(args)
                    self.assertEqual(run.call_args.kwargs["quality_mode"], mode)
                    self.assertEqual(run.call_args.kwargs["save_mode"], "separate")

    def test_legacy_refinement_replays_original_rounds_only(self):
        for steps in mix.MODES.values():
            paired = mix.schedule(metadata(steps, mix.LION_PAIRS), steps)
            self.assertEqual(paired, dict(mix.schedule(metadata(steps), steps),
                                          version=7, updates_per_step=8))
            unique = mix.schedule(metadata(steps, mix.UNIQUE), steps)
            self.assertEqual(unique["version"], 6)
            self.assertEqual(unique["epochs"], 1)
            self.assertEqual(len(set(sum(unique["batches"], []))), steps*500)
            info = metadata(steps, mix.REPEATED)
            legacy = mix.schedule(info, steps)
            for old in (legacy, unique):
                self.assertNotIn("updates_per_step", old)
                for batch, iq in zip(old["batches"], old["iq_batches"], strict=True):
                    self.assertEqual(len(set(iq)), 16)
                    self.assertTrue(set(iq).issubset(batch))
            self.assertEqual(legacy["version"],5)
            self.assertEqual(legacy["epochs"],steps//8)
            for i in range(0, steps, 8):
                self.assertEqual(sorted(sum(legacy["batches"][i:i+8], [])), list(range(4000)))
        with self.assertRaisesRegex(ValueError, "Invalid refinement schedule"):
            mix.schedule(metadata(8), 32)

    def test_source_tasks_and_position_mask(self):
        text = 'def area(a, b):\n    """Return the area of a rectangle with the given sides."""\n    return a*b\nend = 0\n'
        tok = NS(decode=lambda *a, **kw:text, encode=lambda t, **kw:NS(ids=list(t.encode())))
        for expected in ("debug", "explanation", "implementation"):
            label, ids, pos, seg, used = mix._task_window(tok, np.arange(1024), "Python", expected)
            self.assertEqual(label, expected)
            self.assertEqual(len(ids), 1024)
            self.assertEqual(len(set(used)), 64)
            self.assertEqual(pos[seg][0], 0)
            self.assertTrue(np.all(seg[used] == seg[used+1]))
            self.assertTrue(np.all(np.diff(used)>0))

    def test_weighted_kl_gradient(self):
        labels = ["code","code","general","science","science"]
        factors = torch.tensor(scale._domain_weights(labels)).repeat_interleave(3)
        self.assertAlmostEqual(float(factors[:6].sum()/factors.sum()), .25)
        source = torch.randn(15,13).log_softmax(-1)
        x = torch.randn(15,13,requires_grad=True)
        rows = (source.exp()*(source-x.log_softmax(-1))).sum(-1)
        expected = (rows*factors).mean()
        expected.backward()
        got = x.detach().log_softmax(-1)
        actual = quant_kl._divergence(source, got, gradient=True, row_weights=factors)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(got, x.grad)

    def test_partial_resume_matches_uninterrupted_and_rolls_cache(self):
        with job_fixture() as (job,schedule), decoder() as (model,shapes):
            schedule.update(rolling=True, cache_windows=2, batches=[[0,1,2,3]], updates_per_step=1)
            job.state.update(refine_steps=8)
            model.defer_teacher = True
            model.reader.paged_head = lambda key,teacher: model.head
            model.training += (np.array([[0,1,3,4],[2,5,8,10]]*2),)
            model.refine_domains = ["code","general","code","general"]
            model.refine_steps = 8
            cache = TeacherCache(job,schedule,41)
            original = job.save
            def pause(*args, **kwargs):
                original(*args, **kwargs)
                if "refine_partial" in kwargs:
                    raise KeyboardInterrupt
            with (patch.object(job,"save",side_effect=pause),
                  patch.object(scale,"lion_step",side_effect=AssertionError("premature update")),
                  self.assertRaises(KeyboardInterrupt)):
                scale._train(model,cache,job,schedule,shapes,segment=(0,1,.001))
            self.assertEqual(job.state["stage"], "refine 0/8 · 2/4")
            self.assertIsNotNone(cache.read([0,1]))
            restarted = resume.Job(job.key)
            cache = TeacherCache(restarted,schedule,41)
            with patch.object(model,"teacher_logits",wraps=model.teacher_logits) as teacher:
                result, steps = scale._train(model,cache,restarted,schedule,shapes,segment=(0,1,.001))
            self.assertEqual([c.args[0] for c in teacher.call_args_list], [[2,3]])
            self.assertIsNone(cache.read([0,1]))
            self.assertIsNotNone(cache.read([2,3]))
            self.assertEqual(cache.path.stat().st_size, 2*4*41*2)
            self.assertNotIn("refine_partial",restarted.state)
            self.assertEqual(steps[0]["domain_windows"],dict(code=2,general=2))
            self.assertEqual(steps[0]["last_six_lr"],.0005)
            self.assertEqual(steps[0]["tokens"],64)
            self.assertEqual(steps[0]["positions"],16)
            self.assertEqual(steps[0]["update_count"], 1)
            restarted.state.pop("scale_progress")
            direct, full = scale._train(model,cache,restarted,schedule,shapes,segment=(0,1,.001))
            self.assertAlmostEqual(steps[0]["kl"], full[0]["kl"], places=7)
            for i in result:
                for name,p in result[i].items():
                    torch.testing.assert_close(p,direct[i][name],rtol=0,atol=0)

    def test_one_update_after_four_extents_per_step(self):
        with job_fixture() as (job,schedule), decoder() as (model,shapes), patch("builtins.print"):
            model.training = tuple(np.tile(a,(4,1)) for a in model.training)
            model.defer_teacher = True
            model.reader.paged_head = lambda key,teacher: model.head
            model.refine_domains = ["code","general","science","general"]*4
            model.refine_steps = 8
            job.state.update(refine_steps=8)
            job.state["kl_calibration"]["tokens"] = 16*16
            schedule.update(rolling=True, cache_windows=1, updates_per_step=1,
                            batches=[list(range(i,i+4)) for i in range(0,16,4)])
            cache = TeacherCache(job,schedule,41)
            with patch.object(scale,"lion_step", wraps=scale.lion_step) as update:
                _, stats = scale._train(model,cache,job,schedule,shapes,segment=(0,4,scale.LR))
            self.assertEqual(update.call_count,4*model.cfg.num_hidden_layers)
            self.assertEqual([s["partial_batches"] for s in stats], [4]*4)
            self.assertEqual([s["update_count"] for s in stats], [1]*4)
            np.testing.assert_allclose([s["lr"] for s in stats],[.001,.0007,.0004,.0001])
            np.testing.assert_allclose([s["last_six_lr"] for s in stats],[.0005,.00035,.0002,.00005])

    def test_legacy_lion_pairs_resume_exactly_including_uneven_split(self):
        with job_fixture() as (job,schedule), decoder() as (model,shapes), patch("builtins.print"):
            model.training = tuple(np.tile(a,(5,1)) for a in model.training)
            model.defer_teacher = True
            model.reader.paged_head = lambda key,teacher: model.head
            model.refine_domains = ["code","general","science","general"]*5
            model.refine_steps = 8
            job.state.update(refine_steps=8)
            job.state["kl_calibration"]["tokens"] = 20*16
            schedule.update(rolling=True, cache_windows=5, batches=[list(range(20))], updates_per_step=8)
            cache = TeacherCache(job,schedule,41)
            real = scale._teacher_span
            def interrupt(model,cache,batch,step,start,count):
                if start == 5:
                    raise KeyboardInterrupt
                return real(model,cache,batch,step,start,count)
            kwargs = dict(segment=(0,1,.003))
            with patch.object(scale,"_teacher_span",side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
                scale._train(model,cache,job,schedule,shapes,**kwargs)
            restarted = resume.Job(job.key)
            self.assertEqual(restarted.state["stage"],"refine 0/8 · 5/20")
            cache = TeacherCache(restarted,schedule,41)
            with patch.object(scale,"_teacher_span",wraps=real) as reads:
                result, steps = scale._train(model,cache,restarted,schedule,shapes,**kwargs)
            self.assertEqual([call.args[4] for call in reads.call_args_list],[5,10,15])
            summary = steps[0]
            self.assertEqual([p["windows"] for p in summary["updates"]],[2,3]*4)
            self.assertEqual(summary["update_count"],8)
            self.assertEqual(summary["positions"],80)
            self.assertEqual(summary["tokens"],320)
            self.assertEqual(summary["domain_windows"],dict(Counter(model.refine_domains)))
            self.assertAlmostEqual(summary["updates"][0]["lr"],.003)
            self.assertAlmostEqual(summary["updates"][-1]["lr"],.0003)
            self.assertAlmostEqual(summary["updates"][-1]["last_six_lr"],.00015)
            restarted.state.pop("scale_progress")
            direct, full = scale._train(model,cache,restarted,schedule,shapes,**kwargs)
            self.assertAlmostEqual(summary["kl"],full[0]["kl"],places=7)
            torch.testing.assert_close(result,direct,rtol=0,atol=0)

    def test_iq_power_resume_and_smaller_retry_never_double_count(self):
        with job_fixture() as (job,_), patch("builtins.print"):
            model = NS(training=(np.zeros((500,1024)),),device=torch.device("cpu"),safe=False,refine_steps=8)
            matrices = {3:[("v",NS(shape=(4,2)))]}
            indices = list(reversed(range(500)))
            seen = []
            def collect(model,rows,matrices,**kw):
                if len(seen)==125 and not model.safe:
                    raise MemoryError("simulated")
                seen.extend(rows)
                return {"3.v":torch.tensor([sum(rows),len(rows)],dtype=torch.float32)}
            def one(model,rows,matrices,**kw):
                if kw["offset"]:
                    raise KeyboardInterrupt
                return collect(model,rows,matrices,**kw)
            with patch.object(ref,"_projection_sums",side_effect=one), self.assertRaises(KeyboardInterrupt):
                ref._iq_powers(model,indices,matrices,job,5)
            restarted = resume.Job(job.key)
            self.assertEqual(restarted.state["iq_progress"]["done"],125)
            with patch.object(ref,"_projection_sums",side_effect=collect):
                values = ref._iq_powers(model,indices,matrices,restarted,5)
            self.assertTrue(model.safe)
            self.assertEqual(seen,indices)
            self.assertEqual(values["3.v"].tolist(),[sum(indices),500])
            with self.assertRaisesRegex(ValueError,"schedule changed"):
                ref._iq_powers(model,indices[::-1],matrices,restarted,5)
            latest = resume.Job(job.key)
            with patch.object(ref,"_projection_sums",side_effect=AssertionError):
                restored = ref._iq_powers(model,indices,matrices,latest,5)
            torch.testing.assert_close(restored,values,rtol=0,atol=0)

    def test_iq_chunk_sums_match_full_forward(self):
        with decoder() as (model,_):
            matrices = {i:[("mlp.down_proj.weight",None)] for i in range(2)}
            full = ref._projection_sums(model,[0,1,2,3],matrices)
            a = ref._projection_sums(model,[0,1],matrices)
            b = ref._projection_sums(model,[2,3],matrices)
            self.assertIsNone(model.projection_observer)
            for k in full:
                torch.testing.assert_close(a[k]+b[k],full[k])

    def test_32_steps_ignore_plateau_and_keep_best_proposal(self):
        with job_fixture() as (job,_):
            job.state.update(kl_recipe=mix.ACCUMULATED, refine_steps=32, kl_calibration=metadata(32),
                             scale_teacher={"signature":"test"})
            path = job.path("source.gguf")
            path.write_bytes(b"source")
            prior = dict(id="x",sha256=hashlib.sha256(path.read_bytes()).hexdigest(),target_bpw=2.75,
                         profile="IQ2_S",plan={},actual_bpw=2.75)
            def measured(x, coding):
                record = quality(x)
                for split in (record,record["selection"]):
                    split["by_group"] = dict(code=dict(positions=20, top1_matches=10, kl_divergence=coding))
                return record,0.
            trials = [measured(.4,.4),measured(.3,.31),measured(.2,.5)]+[measured(.6,.6)]*6
            rates = []
            def fit(job, source, dest, schedule, start, rate):
                rates.append(rate)
                raw = bytes([start])*6
                dest.write_bytes(raw)
                return [dict(tokens=512000,positions=32000,cache_hit=False)]*4, hashlib.sha256(raw).hexdigest()
            def publish(src,dest,profile,result):
                dest.write_bytes(src.read())
                result["sha256"]=hashlib.sha256(dest.read_bytes()).hexdigest()
            target = job.path("publish.part")
            with (patch.dict(sys.modules,export31=NS(inspect=lambda *a,**kw:dict(prior))),
                  patch.object(q,"resolve_model",return_value=(path,prior)),
                  patch.object(ref,"_measure",side_effect=trials) as evaluate,
                  patch.object(ref,"_fit",side_effect=fit),
                  patch.object(ref,"_proposal",side_effect=lambda job,p,*a:p),
                  patch.object(ref,"_publish_bytes",side_effect=publish)):
                result = ref.refine(job, prior, target)["refinement"]
            self.assertEqual(evaluate.call_count,9)
            self.assertEqual(target.read_bytes(),bytes(6))
            self.assertEqual(result["selected"],"round-1-scale")
            self.assertFalse(result["history"][1]["code_guard"])
            self.assertFalse(result["stopped_early"])
            self.assertEqual(result["tokens"],16384000)
            self.assertEqual(result["unique_train_tokens"],16384000)
            self.assertEqual(result["epochs"],1)
            self.assertEqual(result["inputs_per_step"],512000)
            self.assertEqual(result["kl_positions"],1024000)
            self.assertEqual(result["recipe"], "refine-iq-v5")
            self.assertEqual(result["updates_per_step"], 1)
            self.assertEqual(result["optimizer_updates"], 32)
            self.assertEqual(rates[:2], [.001, .0005])
            self.assertEqual(result["iq_tokens_per_pass"], 512000)
            self.assertEqual(result["iq_layer_limit"], 12)
            self.assertEqual(result["iq_block_fraction"], .125)
            self.assertEqual(result["initial_lr"], .001)
            self.assertTrue(result["passed"])
