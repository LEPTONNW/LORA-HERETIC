# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic CPU coverage. Does not require models or calibration files."""
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextConfig, Gemma4TextDecoderLayer, KVSharingDict,
)
from heretic import quant_block as qb
from heretic import quant_memory as qm
from heretic.quantization import TOOLS


def miniature():
    cfg = Gemma4TextConfig(hidden_size=128, num_hidden_layers=2, intermediate_size=512,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                           global_head_dim=64, num_global_key_value_heads=2, attention_k_eq_v=True,
                           layer_types=["sliding_attention", "full_attention"],
                           hidden_size_per_layer_input=0, sliding_window=16)
    cfg._attn_implementation = "eager"
    return cfg


class BlockTests(TestCase):
    def setUp(self):
        torch.manual_seed(32)
        self.cfg = miniature()
        self.pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]]).repeat(3, 1)
        self.seg = torch.tensor([[0]*4 + [1]*4]).repeat(3, 1)
        self.x = torch.randn(3, 8, self.cfg.hidden_size)
        self.cpu = torch.device("cpu")

    def test_forward_and_shard_gradients(self):
        for index in (0, 1):
            base = Gemma4TextDecoderLayer(self.cfg, index).eval()
            state = base.state_dict()
            block, rows = qb._context(self.cfg, index, state, self.pos, self.seg, self.cpu)
            matrices = {k: state[v] for k, v in qb.NAMES.items() if v in state}
            self.assertEqual("v" in matrices, index == 0)
            x = self.x[:1]
            angles, mask = rows[0]
            mask = mask.float()
            with torch.no_grad():
                expected = base(x, position_embeddings=angles, attention_mask=mask,
                                position_ids=self.pos[:1], shared_kv_states=KVSharingDict(None))
            gradients = []
            for parts in (1, 2):
                gains = {k: torch.ones(len(w), w.shape[1]//32, requires_grad=True)
                         for k, w in matrices.items()}
                mid, out = qb.forward(block, x, matrices, gains, angles, mask, parts)
                torch.testing.assert_close(out, expected, rtol=2e-5, atol=1e-5)
                # End-of-layer loss alone must reach both attention and MLP.
                out.square().mean().backward()
                gradients.append({k: p.grad for k, p in gains.items()})
                self.assertTrue(all(p.grad.abs().sum() > 0 for p in gains.values()))
            for name in matrices:
                torch.testing.assert_close(gradients[0][name], gradients[1][name], atol=1e-6, rtol=2e-4)

    def test_lion_accumulates_then_clears(self):
        p = torch.ones(2, requires_grad=True)
        m = torch.tensor([.1, .1])
        for g in [torch.tensor([1., 2.]), torch.tensor([-2., -6.])]:
            (p*g/2).sum().backward()
        qb.lion_step({"x": p}, {"x": m}, .003)
        torch.testing.assert_close(p, torch.tensor([.997, 1.003]))
        torch.testing.assert_close(m, torch.tensor([.07, -.005]))
        self.assertIsNone(p.grad)

    def test_ggml_scale_layouts(self):
        path = TOOLS.parent / "llama.cpp-b12977" / "gguf-py"
        if not (path/"gguf").is_dir():
            self.skipTest("GGUF tools required")
        with patch.object(sys, "path", [str(path), *sys.path]):
            import gguf
        rng = np.random.default_rng(7)
        for name, offsets in qb.SCALES.items():
            kind = gguf.GGMLQuantizationType[name]
            width, size = gguf.GGML_QUANT_SIZES[kind]
            data = rng.integers(0, 256, (2, 3, size), dtype=np.uint8)
            if name == "IQ1_M":
                words = data[...,48:].view("<u2")
                words[:] = (words & 0xfff) | np.array([0,0,0,0x3000],dtype=np.uint16)
            for offset in offsets:
                j = offset % size
                data[..., j:j+2].view("<f2")[:] = .125
            tensor = SimpleNamespace(tensor_type=kind, data=data, n_elements=6*width)
            p = qb.Packed.from_tensor(tensor, (2, 3*width), gguf.GGML_QUANT_SIZES)
            a = gguf.dequantize(data.reshape(-1, size), kind)
            changed = p.scaled(torch.full((2, 3), 1.03125))
            b = gguf.dequantize(changed.data.reshape(-1, size), kind)
            np.testing.assert_allclose(b, a*1.03125, rtol=1e-6, atol=1e-6, err_msg=name)
            self.assertFalse(np.shares_memory(changed.data, data))

    def test_two_layer_propagation_and_rounded_recheck(self):
        x = self.x.bfloat16()
        rows = qb.Streams(x, x*.99, self.pos, self.seg, 2)
        rng = np.random.default_rng(23)
        accepted = 0
        for index in (0, 1):
            state = Gemma4TextDecoderLayer(self.cfg, index).bfloat16().state_dict()
            packed = {}
            for name, key in qb.NAMES.items():
                if key not in state:
                    continue
                shape = state[key].shape
                raw = np.empty((shape[0], shape[1]//32, 34), dtype=np.uint8)
                raw[..., :2].view("<f2")[:] = .001
                raw[..., 2:] = rng.integers(-60, 60, (*raw.shape[:2], 32), dtype=np.int8).view("u1")
                packed[name] = qb.Packed(raw, SimpleNamespace(name="Q8_0"), tuple(shape), 32)
            def decode(p):
                d = p.data[..., :2].view("<f2").astype("f4")
                return torch.from_numpy((p.data[..., 2:].view("i1")*d).reshape(p.shape))
            for name, p in packed.items():
                target = decode(p)
                target[::2] *= 1.025
                state[qb.NAMES[name]] = target.bfloat16()
            previous = rows.student.clone()
            with patch.object(qb.Packed, "decode", decode):
                ref, propagated = qb.propagate(self.cfg, index, state, packed, rows, self.cpu, 1)
                self.assertFalse(propagated.requires_grad)
                self.assertFalse(torch.equal(ref, propagated))
                candidate, meta = qb.run_layer(self.cfg, index, state, packed, rows, self.cpu, steps=4)
                torch.testing.assert_close(rows.teacher,ref,rtol=0,atol=0)
                block, context = qb._context(self.cfg, index, state, self.pos, self.seg, self.cpu)
                matrices = {k: decode(p) for k, p in (candidate or packed).items()}
                expected = qb.forward(block, previous[:1], matrices, None, *context[0], 1)[1]
                torch.testing.assert_close(rows.student[:1], expected, rtol=0, atol=0)
                if index == 0:
                    # Simulate a row filter rejecting all rows. Only the selected
                    # bytes may supply the student stream for the next block.
                    compared = qb.Streams(x, x*.99, self.pos, self.seg, 2,
                                          guarded=True, compare_full=True)
                    def reject(i, state, old, filtered, device):
                        for name, p in filtered.items():
                            p.data[:] = old[name].data
                        return dict.fromkeys(old,0), dict.fromkeys(old,0)
                    with patch.object(qb, "guard_block_rows", side_effect=reject):
                        chosen, info = qb.run_layer(self.cfg, index, state, packed, compared,
                                                    self.cpu, steps=4)
                    self.assertEqual(info["block_comparison"]["selected"],
                                     "full" if candidate else "original")
                    self.assertEqual(bool(chosen), bool(candidate))
                    torch.testing.assert_close(compared.student,rows.student,rtol=0,atol=0)
                    # Same partial accumulation as the final balanced update.
                    partial = qb.Streams(x.repeat(3,1,1)[:8], (x*.99).repeat(3,1,1)[:8],
                                         self.pos.repeat(3,1)[:8], self.seg.repeat(3,1)[:8],
                                         6, single_pass=True)
                    _, stats = qb.run_layer(self.cfg, index, state, packed, partial, self.cpu, steps=2)
                    self.assertEqual(stats["backward_passes"], 6)
                    self.assertEqual(stats["processed_train_tokens"], 6*8)
                    self.assertEqual(stats["code_search"]["draws"], 6)
            self.assertLessEqual(meta["after_nmse"], meta["before_nmse"])
            self.assertEqual(meta["backward_passes"], 8)
            accepted += int(meta["accepted"])
        self.assertGreater(accepted, 0)

    def test_vram_admission_and_retry(self):
        budget = qm.Budget(1000, 100, 50, 1000)
        self.assertEqual(budget.plan(100, 700, 8), (95, 1))
        self.assertEqual(budget.plan(100, 701, 8), (90, 2))
        self.assertEqual(budget.plan(100, 700, 8, safe=True), (85, 2))
        self.assertEqual(budget.plan(800, 700, 8), (90, None))
        log = []
        def job(device, parts):
            if parts < 4:
                raise torch.cuda.OutOfMemoryError()
            return parts
        with (patch.object(qm, "_snapshot", return_value=budget),
              patch.object(qm, "_measure", return_value=nullcontext()),
              patch.object(torch.cuda, "empty_cache")):
            self.assertEqual(qm.run_bounded(job, (100, 700, 8), torch.device("cuda:0"), log), 4)
        self.assertEqual([v["limit_pct"] for v in log], [95, 85, 85])
        self.assertEqual([v["oom"] for v in log], [True, True, False])

    def test_window_indices_disjoint(self):
        ids = torch.arange(20).reshape(-1, 1)
        chosen, pos, seg, indices = qb.windows(ids[:14], ids[14:], ids, ids)
        self.assertEqual(indices, [*range(14), 14, 19])
        _, _, _, prior = qb.windows(ids[:14], ids[14:], ids, ids, legacy=True)
        self.assertEqual(prior, [0, 4, 9, 13, 14, 19])
        _, _, _, balanced = qb.windows(ids[:14], ids[14:], ids, ids, balanced=True)
        self.assertEqual(len(set(balanced)), 10)
        self.assertEqual(balanced[-3:], [13,14,19])
        stream = qb.Streams(None, None, None, None, 65)
        draws = [j for i in range(qb.STEPS) for j in stream.batch(i)]
        self.assertEqual(draws, [*range(65), *range(63)])
        self.assertEqual(len(draws)*1024, 131072)
        self.assertEqual(len(set(draws))*1024, 66560)
        self.assertTrue(torch.equal(chosen, pos) and torch.equal(pos, seg))

    def test_restart_restores_residual_and_repairs_torn_layer(self):
        self._test_resume(None)

    def test_selective_resume_restores_forward_only_stream(self):
        self._test_resume([1])

    def test_new_hq_and_balance_stream_resume(self):
        self._test_resume(None, mixed=True)
        self._test_resume([1], mixed=True)

    def _test_resume(self, selected, mixed=False):
        import json
        import tempfile
        from pathlib import Path
        from heretic import quant_resume as qr, quant_report
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as parent, tempfile.TemporaryFile() as out:
            root = Path(tmp).resolve()
            (root/"config.json").write_text('{"text_config":{}}')
            out.write(bytes(68))
            parent.write(bytes(68))
            parent.flush()
            parent.seek(0)
            cfg = SimpleNamespace(hidden_size=2, vocab_size=16, num_hidden_layers=2)
            kind = type("Kind", (), {"name":"Q8_0"})
            tensors = {str(i):SimpleNamespace(tensor_type=kind, data=np.zeros((1,34),dtype=np.uint8),
                       n_elements=32, data_offset=i*34) for i in range(2)}
            reader = SimpleNamespace(names={"0":"0","1":"1"}, tensors=tensors,
                pair=lambda *a,**kw:(torch.zeros(16,2,dtype=torch.bfloat16),)*2,
                reader=SimpleNamespace(data=SimpleNamespace(flush=lambda:None)))
            data = {k:torch.zeros(n,8,dtype=torch.long) for k,n in (
                    ("train",4),("validation",2),("positions",6),("segments",6))}
            d = SimpleNamespace(cfg=root, work=root, json=json, load_file=lambda *a,**kw:data,
                paths=lambda i:{qb.NAMES["q"]:str(i)}, pre="mock", dev="cpu", bf=torch.bfloat16,
                gguf=SimpleNamespace(GGML_QUANT_SIZES={kind:(32,34)}),
                layerweights=lambda *a:{qb.NAMES["q"]:torch.zeros(1,32)})
            calls = []
            def propagate(config,i,state,packed,rows,device,parts):
                self.assertEqual(i, 0)
                calls.append(i)
                return rows.teacher, rows.student + 1
            def simulate(config,i,state,packed,rows,device,**kwargs):
                if selected:
                    self.assertEqual(i, 1)
                    self.assertEqual(kwargs["steps"],64 if mixed else qb.BALANCED_STEPS)
                if mixed:
                    self.assertEqual(kwargs["steps"],64 if selected else 128)
                    self.assertTrue(rows.single_pass)
                    self.assertEqual(rows.train,256 if selected else 512)
                calls.append(i)
                self.assertEqual(float(rows.student.mean()), i+0.)
                if len(calls) == 2:
                    packed["q"].data[:] = 123
                    raise KeyboardInterrupt
                self.assertEqual(packed["q"].data.sum(), 0)
                rows.student.add_(1)
                return None, dict(attempts=[{"oom":False}])
            with (patch.object(qr,"HOME",root/"jobs"),
                  patch.dict(sys.modules, dense31=d, capture_dense31=SimpleNamespace(
                      Gemma4TextConfig=lambda **kw:cfg)),
                  patch.object(quant_report, "_Weights",return_value=reader),
                  patch.object(qb,"sizing",return_value=(1,1,1)),
                  patch.object(qb,"propagate",propagate),
                  patch.object(qb,"run_layer",simulate)):
                job = qr.Job("d"*32, ["--quality","balanced" if selected else "high"])
                if mixed:
                    n = 256 if selected else 512
                    job.joint_data = [np.zeros((n,8), dtype=np.int32) for _ in range(3)]
                    job.state.update(joint_recipe="test", joint_calibration=dict(
                        mode=job.state["args"][1], recipe="test", tokens=n*8, windows={"test":n}))
                job.bind("models","IQ2_S","test","sig","tok",root,"alloc",None)
                with self.assertRaises(KeyboardInterrupt):
                    qb.refine_blocks(out, parent=parent, job=job, selected=selected)
                resumed = qr.Job(job.key)
                if mixed:
                    resumed.joint_data = job.joint_data
                result = qb.refine_blocks(out, parent=parent, job=resumed, selected=selected)
                if mixed:
                    self.assertEqual(result["processed_train_tokens"], n*8)
                    self.assertEqual(result["last_accumulation"], 4)
                    self.assertEqual(result["validation_indices"], [4,5])
                if selected:
                    self.assertEqual(result["selected_layers"], [1])
                    self.assertEqual(result["forward_only_layers"], [0])
                    self.assertEqual(result["layers"][0]["backward_passes"],0)
                self.assertEqual(len(result["layers"]),2)
                self.assertEqual(calls,[0,1,1])
