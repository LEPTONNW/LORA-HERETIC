# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small, offline fixtures. Never load user models or download any dataset."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer

from heretic import quant_block as qb, quant_plus as qp, quant_plus_state as pause
from heretic import quant_resume as qr, quant_report, quantization as q, quant_repair
from test_quant_block import miniature


class PlusTests(TestCase):
    def test_budgets_include_last_partial_update(self):
        for p in range(1, 101):
            b = qp.Budget(p)
            self.assertLessEqual(abs(b.tokens - max(4096000,335544320*p/100)), .5)
            self.assertEqual(b.windows, (b.tokens+1023)//1024)
            self.assertGreater(b.steps, 0)
            start, n, offset, last = b.cohort(b.steps-1)
            self.assertEqual((b.steps-1)*4096 + sum(last), b.tokens)
            self.assertLessEqual(start+n, b.windows)
            self.assertLessEqual(offset+len(last), n)
            self.assertEqual(start+n, b.windows)
            self.assertEqual(start+offset+len(last), b.windows)
            self.assertLessEqual(b.windows, 327680)
        self.assertEqual(qp.Budget(1, legacy=True).tokens, 3355443)
        self.assertEqual(qp.Budget(100, repeat=True).windows, 16384)
        self.assertEqual(qp.Budget(100, repeat=True).cohort(4096)[0], 0)
        self.assertEqual(qp.Budget(100).cohort(4096)[0], 16384)
        for p, tokens, steps in ((1,4096000,1000), (5,16777216,4096), (10,33554432,8192), (100,335544320,81920)):
            b = qp.Budget(p)
            self.assertEqual((b.tokens, b.steps), (tokens, steps))
            used = np.zeros(b.windows, dtype=int)
            for i in range(steps):
                start, n, offset, sizes = b.cohort(i)
                self.assertEqual(start+offset, 4*i)
                used[start+offset:start+offset+len(sizes)] += sizes
            self.assertGreater(used.min(), 0)
            self.assertEqual(used.sum(), tokens)
            self.assertTrue((used <= 1024).all())

    def test_cli_and_repair(self):
        args = ["--quality", "high_plus", "--gsq-percent", "67"]
        with patch.object(q, "run") as run, patch.object(quant_repair, "rebuild") as rebuild:
            q._dispatch(args+["models", "IQ2_S", "demo"])
            self.assertEqual(run.call_args.kwargs["gsq_percent"], 67)
            self.assertEqual(run.call_args.kwargs["quality_mode"], "high_plus")
            q._dispatch(args+["--fresh-measurements", "--replace-approved", "key", "receipt", "demo"])
            self.assertEqual(rebuild.call_args.kwargs["gsq_percent"], 67)
            self.assertTrue(rebuild.call_args.kwargs["fresh"])
            for bad in ("0", "101", "-5", "1.2", "3%", "", "01"):
                with self.assertRaises(ValueError):
                    q._dispatch(args[:-1]+[bad, "models", "IQ2_S", "demo"])
            with self.assertRaises(ValueError):
                q._dispatch(args[:2]+["models", "IQ2_S", "demo"])
            with self.assertRaises(ValueError):
                q._dispatch(["--quality", "high", *args[2:], "models", "IQ2_S", "demo"])
            self.assertEqual(run.call_count, 1)

    def test_public_cache_and_resume_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cache = root/"cache"
            with patch.object(qp, "_encode", side_effect=lambda f, n: np.arange(n, dtype="<i4")) as encode:
                a = qp.prepare(root, cache, "tok", 1, None)
                b = qp.prepare(root, cache, "tok", 2, None)
                c = qp.prepare(root, cache, "tok", 1, None)
                self.assertEqual(encode.call_count, 2)
                self.assertEqual(a.metadata, c.metadata)
                self.assertEqual(len(list(cache.glob("*.bin"))), 1)
                self.assertTrue(np.array_equal(a.ids, b.ids[:a.budget.windows]))
                job = SimpleNamespace(state={"gsq_plus":b.metadata})
                with self.assertRaises(ValueError):
                    qp.prepare(root, cache, "tok", 1, job)
                path = next(cache.glob("*.bin"))
                with path.open("r+b") as f:
                    f.write(bytes(32))
                qp.prepare(root, cache, "tok", 2, job)
                self.assertEqual(encode.call_count, 3)

    def test_mock_text_tokenization(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            tok = Tokenizer(models.WordLevel({"A":1, "B":2, "<eos>":0}))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            tok.save(str(root/"tokenizer.json"))
            with patch.object(qp, "_texts", lambda: (x for x in [["A B","B A"]])):
                self.assertEqual(qp._encode(root, 5).tolist(), [1,2,0,2,1])

    def test_pause_preserves_errors_and_checksums(self):
        with self.assertRaisesRegex(OSError, "disk full"):
            with pause.pausable(True):
                self.assertTrue(pause.defer_pause())
                raise OSError("disk full")
        self.assertFalse(pause.requested())
        self.assertFalse(pause.defer_pause())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with patch.object(qr, "HOME", root/"jobs"):
                job = qr.Job("e"*32, ["--quality","high_plus","--gsq-percent","1"])
                job.bind("models","IQ2_S","demo","sig","tok",root,"alloc",None)
                groups = ({"q": torch.arange(12, dtype=torch.float32)},)
                p = qb.Packed(np.arange(34, dtype=np.uint8).reshape(1,1,34), None, (1,32),32)
                pause.save(job, 2, 10, groups, {"q":p})
                p.data.fill(0)
                groups[0]["q"].zero_()
                progress, best = pause.restore(job, 2, groups, {"q":p})
                self.assertEqual(progress["step"], 10)
                self.assertEqual(best["q"].data.sum(), sum(range(34)))
                self.assertEqual(groups[0]["q"].sum().item(), sum(range(12)))
                with job.path("lion0.bin").open("r+b") as f:
                    f.write(b"x")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    pause.restore(job, 2, groups, {"q":p})

    def test_two_layers_chunk_replay_pause_resume(self):
        for mode in ("legacy_plus","high","balanced","high_plus"):
            with self.subTest(mode=mode):
                self._two_layers(mode)

    def _two_layers(self,mode):
        from heretic import quant_calibration as cal
        plus_mode = mode in ("legacy_plus","high_plus")
        torch.manual_seed(151)
        cfg = miniature()
        cfg.vocab_size = 16
        args = ["--quality", "high_plus", "--gsq-percent", "100", "models", "IQ2_S", "demo"]
        if not plus_mode:
            args = ["--quality",mode,"models","IQ2_S","demo"]
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as parent, tempfile.TemporaryFile() as out:
            root = Path(tmp).resolve()
            (root/"config.json").write_text('{"text_config":{}}')
            kind = type("Kind", (), {"name":"Q8_0"})
            states = [Gemma4TextDecoderLayer(cfg, i).bfloat16().state_dict() for i in range(2)]
            tensors = {}
            rng = np.random.default_rng(991)
            def decode(p):
                d = p.data[..., :2].view("<f2").astype("f4")
                return torch.from_numpy((p.data[..., 2:].view("i1")*d).reshape(p.shape))
            for i, state in enumerate(states):
                for k in qb.NAMES.values():
                    if k not in state:
                        continue
                    shape = state[k].shape
                    raw = np.empty((shape[0], shape[1]//32, 34), dtype=np.uint8)
                    raw[..., :2].view("<f2")[:] = .001
                    raw[..., 2:] = rng.integers(-60,60,(*raw.shape[:2],32),dtype=np.int8).view("u1")
                    tensors[str(i)+k] = SimpleNamespace(tensor_type=kind, data=raw, name=k,
                        n_elements=state[k].numel(), data_offset=parent.tell())
                    parent.write(raw.tobytes())
                    state[k] = (decode(qb.Packed(raw,kind,shape,32))*1.03).bfloat16()
            initial = {k:v.data.copy() for k,v in tensors.items()}
            parent.flush()
            embed = torch.randn(16, cfg.hidden_size, dtype=torch.bfloat16)
            reader = SimpleNamespace(names={k:k for k in tensors}, tensors=tensors,
                pair=lambda *a, **kw:(embed,embed),
                reader=SimpleNamespace(data=SimpleNamespace(flush=lambda:None)))
            data = dict(train=torch.zeros(4,8,dtype=torch.long), validation=torch.randint(16,(2,8)),
                        positions=torch.arange(8).repeat(6,1), segments=torch.zeros(6,8,dtype=torch.long))
            d = SimpleNamespace(cfg=root, work=root, json=json, load_file=lambda *a,**kw:data,
                paths=lambda i:{k:str(i)+k for k in qb.NAMES.values()}, pre="mock", dev="cpu", bf=torch.bfloat16,
                gguf=SimpleNamespace(GGML_QUANT_SIZES={kind:(32,34)}), layerweights=lambda i,device:states[i])
            nrows = 32 if mode == "high_plus" else 16
            ids = rng.integers(0,16,(nrows,8),dtype=np.int32)
            positions = np.tile(np.arange(8,dtype=np.int32),(nrows,1))
            segments = np.zeros_like(positions)
            segments[1::2,4:] = 1
            positions[1::2,4:] -= 4
            def train(job):
                if not plus_mode:
                    if job is None:
                        raise AssertionError("Expanded joint training needs a bound job")
                    job.state.update(joint_recipe=cal.LARGE, joint_calibration=dict(
                        recipe=cal.LARGE,mode=mode,windows={"example":16},tokens=128))
                    job.joint_data = (ids,positions,segments)
                    return qb.refine_blocks(out,parent=parent,job=job,
                                            selected=[1] if mode=="balanced" else None)
                legacy = mode == "legacy_plus"
                plus = qp.Calibration(qp.Budget(100, legacy=legacy), ids, {"percent":100}, job,
                                      None if legacy else positions,None if legacy else segments)
                if mode == "high_plus":
                    from heretic.quant_plus_unique import PagedCalibration
                    plus = PagedCalibration(plus.budget, plus.metadata, job, (ids, positions, segments), None)
                return qb.refine_blocks(out, parent=parent, job=job, plus=plus)
            update = qb.CodeSearch.update
            calls = 0
            def stop(search, lr):
                nonlocal calls
                update(search, lr)
                calls += 1
                if calls == (14 if plus_mode else (2 if mode=="balanced" else 6)):
                    self.assertTrue(pause.defer_pause())
            with (patch.object(qr,"HOME",root/"jobs"),
                  patch.multiple(qp,LENGTH=8,BATCH=32,EPOCHS=2,COHORT=8,FULL=256 if mode=="high_plus" else 235),
                  patch.dict(sys.modules,dense31=d,capture_dense31=SimpleNamespace(Gemma4TextConfig=lambda **kw:cfg)),
                  patch.object(quant_report,"_Weights",return_value=reader),
                  patch.object(qb.Packed,"decode",decode)):
                if plus_mode:
                    baseline = train(None)
                else:
                    with qr.session(args):
                        job = qr.active
                        job.bind("models","IQ2_S","demo","sig","tok",root,"alloc",None)
                        baseline = train(job)
                wanted = {k:v.data.copy() for k,v in tensors.items()}
                for k,v in tensors.items():
                    v.data[:] = initial[k]
                with self.assertRaises(KeyboardInterrupt), qr.session(args), patch.object(qb.CodeSearch,"update",stop):
                    job = qr.active
                    job.bind("models","IQ2_S","demo","sig","tok",root,"alloc",None)
                    train(job)
                self.assertEqual(job.state["plus_progress"]["step"], 6 if plus_mode else 2)
                self.assertEqual(qr.pending()[0]["gsq_percent"], 100 if plus_mode else None)
                with qr.session(["--resume",job.key]) as saved:
                    self.assertEqual(saved, args)
                    report = train(qr.active)
                    self.assertIsNone(qr.active.state["plus_progress"])
                expected_tokens = {"legacy_plus":235,"high_plus":256}.get(mode,128)
                self.assertEqual(report["processed_train_tokens"], expected_tokens)
                for r, expected in zip(report["layers"], baseline["layers"], strict=True):
                    self.assertEqual(r["processed_train_tokens"],0 if r.get("forward_only") else expected_tokens)
                    if r.get("forward_only"):
                        self.assertEqual(mode,"balanced")
                        continue
                    self.assertEqual(r["backward_passes"],(expected_tokens+7)//8)
                    self.assertEqual(r["validation"], expected["validation"])
                for k,v in tensors.items():
                    self.assertTrue(np.array_equal(v.data,wanted[k]))
                self.assertEqual(qr.pending(), [])
