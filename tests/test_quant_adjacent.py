# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic end-to-end KL schedules. No calibration files, real models or GGUFs."""
import math
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_adjacent as adj, quant_kl as kl, quant_resume as resume
from heretic.quant_budget import iq2_floors


def row(key, index, grid):
    return dict(name=key, layer=index, n=256, influence=1,
                types={k: {"validation": 1/(i+1)} for i, k in enumerate(grid)})


class AdjacentTests(TestCase):
    def test_all_profiles_adjacent_per_gate_with_protection(self):
        for profile, grid in adj.GRIDS.items():
            floors = list(iq2_floors()) if profile == "IQ2_S_M" else []
            keys = floors + [f"w{i}" for i in range(410-len(floors))]
            rows = [row(k, i%60, grid) for i, k in enumerate(keys)]
            rows.append(row("emb", 60, grid))
            current = {k: grid[i%len(grid)] for i, k in enumerate(keys)}
            plans = adj.neighborhoods(rows, current, set(floors), profile)
            self.assertEqual(len(plans), 1 if profile=="Q4_K_M" else 2)
            for plan in plans:
                self.assertEqual(len(plan), 357 if floors else 410)
                self.assertEqual(set(plan), set(keys)-set(floors))
                for key, fmt in plan.items():
                    self.assertEqual(abs(grid.index(fmt)-grid.index(current[key])), 1)
            for key in plans[0]:
                if current[key] not in (grid[0], grid[-1]):
                    self.assertNotEqual(plans[0][key], plans[1][key])
            repaired = keys[-1]
            for plan in adj.neighborhoods(rows, current, {*floors, repaired}, profile):
                self.assertNotIn(repaired, plan)

    def test_exact_noop_detection(self):
        self.assertFalse(adj.movable([(2, 3), (4, 6)]))
        self.assertFalse(adj.movable([(2, 3), (6, 4)]))
        self.assertTrue(adj.movable([(2, 3), (6, 4), (2, 3)]))

    def test_switch_checkpoint_and_equal_byte_winner(self):
        self._check_switch(None)

    def test_joint_kl_preserves_four_budgets_and_resumes(self):
        from heretic.quant_groups import GROUPS
        self._check_switch({str(i):GROUPS[i%4] for i in range(24)})

    def _check_switch(self, groups):
        grid = adj.GRIDS["IQ2_S"]
        rows = [row(str(i), i, grid) for i in range(len(groups) if groups else 12)]
        current = {r["name"]: grid[i%3] for i,r in enumerate(rows)}
        sizes = dict(zip(grid, [8,12,16,20,24]))
        tensors = {k:NS(n_bytes=sizes[fmt]) for k,fmt in current.items()}
        reader = NS(names={k:k for k in current}, tensors=tensors)
        calls = []
        encodes = []
        def spec(k, fmt):
            return NS(name=fmt), (1,256), 256, sizes[fmt], sizes[fmt]

        def encode(k, fmt, layer_cache):
            encodes.append((k,fmt))
            return kl.Packed(np.zeros((1,1,sizes[fmt]), np.uint8), NS(name=fmt), (1,256), 256)

        class Model:
            def __init__(self, reader, options):
                self.info, self.keys, self.alternatives = {}, list(options), options
            def score(self, choice):
                return 10.-float(sum(choice))/100
            def __call__(self, choice):
                amount = sum((self.alternatives[k].data.nbytes-tensors[k].n_bytes)*int(c)
                             for k,c in zip(self.keys, choice))
                if amount:
                    raise AssertionError("byte drift")
                if groups:
                    for tag in set(groups.values()):
                        drift = sum((self.alternatives[k].data.nbytes-tensors[k].n_bytes)*int(c)
                                    for k,c in zip(self.keys, choice) if groups[k]==tag)
                        if drift:
                            raise AssertionError("group budget drift")
                calls.append((list(choice), [v.kind.name for v in self.alternatives.values()]))
                return self.score(choice), -torch.ones(len(choice))

        def run(job):
            return kl._adjacent(reader, rows, current, set(), "IQ2_S", job, math.inf, groups=groups)
        with (TemporaryDirectory() as tmp, patch.object(resume, "HOME", Path(tmp).resolve()/"jobs"),
              patch.object(adj,"spec",spec), patch.object(kl,"ModelKL",Model),
              patch.object(kl,"_option",encode), redirect_stdout(StringIO())):
            expected, chosen, all_info = run(None)
            self.assertEqual(len(calls),64)
            if groups:
                self.assertEqual(set(all_info["moving_groups"]),set(groups.values()))
                self.assertTrue(all_info["joint_kl"])
                self.assertEqual(len(calls[0][0]),len(groups))
            self.assertTrue(chosen)
            trace = list(calls)
            calls.clear()
            encodes.clear()
            job = resume.Job("a"*32, ["--quality","high"])
            job.bind("models","IQ2_S","test","sig","tok",Path(tmp),"alloc",None)
            save = job.save
            def cancel(stage, **kw):
                save(stage, **kw)
                if stage == "KL 11/32":
                    raise KeyboardInterrupt
            with patch.object(job,"save",cancel), self.assertRaises(KeyboardInterrupt):
                run(job)
            self.assertEqual(len(calls),22)
            job = resume.Job(job.key)
            actual, overrides, report = run(job)
            self.assertEqual(actual,expected)
            self.assertEqual(set(chosen),set(overrides))
            self.assertEqual(calls,trace)
            self.assertEqual(report["finalists"],all_info["finalists"])
            self.assertEqual([t["step"] for t in report["history"]], list(range(1,33)))
            self.assertEqual([t["neighborhood"] for t in report["history"]], ([1]*8+[2]*8)*2)
            self.assertEqual(len(encodes),len(set(encodes)))
            self.assertEqual(report["packed_cache_bytes"],job.path("options.bin").stat().st_size)
            self.assertTrue(all(not v.data.flags.writeable for v in overrides.values()))
            del overrides
            with job.path("options.bin").open("r+b") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "checksum"):
                run(resume.Job(job.key))

    def test_real_gemma_layer_all_seven_kl_gates(self):
        from transformers.models.gemma4 import modeling_gemma4 as gm
        from heretic import quant_block as qb, quant_repair as repair
        if __package__:
            from .test_quant_block import miniature
        else:
            from test_quant_block import miniature
        torch.manual_seed(723)
        cfg = miniature()
        cfg.num_hidden_layers = 1
        cfg.layer_types = cfg.layer_types[:1]
        layer = gm.Gemma4TextDecoderLayer(cfg, 0).eval().requires_grad_(False)
        state = layer.state_dict()
        keys = list(qb.NAMES.values())
        alternatives = {k:NS(data=state[k]+.01*torch.randn_like(state[k]),kind=None) for k in keys}
        tensors = {k:NS(data=v,n_elements=v.numel(),tensor_type=None) for k,v in state.items()}
        d = NS(bf=torch.float32, hdr={k: {"shape": v.shape} for k,v in state.items()},
               paths=lambda i:{k:k for k in state}, read=lambda k:state[k])
        m = object.__new__(kl.ModelKL)
        m.device, m.cfg, m.first = torch.device("cpu"), cfg, 0
        m.keys = {k:i for i,k in enumerate(keys)}
        m.reader = NS(names={k:k for k in state},tensors=tensors)
        m.alternatives = alternatives
        m.x = torch.randn(1,8,128)
        m.pos = torch.arange(8)[None]
        m.used = torch.ones_like(m.pos,dtype=torch.bool)
        m.norm = torch.nn.LayerNorm(128)
        m.cap, m.head = 5., torch.randn(31,128)
        m.ref = torch.randn(8,31).log_softmax(-1)
        m.mask = torch.zeros(1,1,8,8)
        kind = cfg.layer_types[0]
        angles = gm.Gemma4TextRotaryEmbedding(cfg,device=m.device)(m.mask,m.pos,kind)
        m.angles = {kind:angles}
        choice = [0,1,0,1,0,1,0]
        g = torch.tensor(choice,dtype=torch.float32,requires_grad=True)
        w = {k:torch.lerp(state[k], alternatives[k].data, g[j]) for j,k in enumerate(keys)}
        out = torch.func.functional_call(layer,w,(m.x,),dict(position_embeddings=angles,
            attention_mask=m.mask,position_ids=m.pos,shared_kv_states=gm.KVSharingDict(None)))
        logits = kl._logits(m.norm(out[m.used]),m.head,m.cap)
        loss = (m.ref.exp()*(m.ref-logits.log_softmax(-1))).sum(-1).mean()
        grad, = torch.autograd.grad(loss,g)
        with (patch.dict(sys.modules,dense31=d,capture_dense31=gm),
              patch.object(repair,"_unpack",side_effect=lambda data,*a,**kw:data) as unpack):
            result, backward = m(choice)
            self.assertEqual(unpack.call_count, 3*len(keys))
            self.assertAlmostEqual(m.score(choice),result,places=5)
        self.assertTrue((backward.abs()>0).all())
        self.assertAlmostEqual(float(loss.detach()),result,places=5)
        torch.testing.assert_close(backward,grad,rtol=2e-4,atol=2e-5)
