# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from heretic import quant_portable_encode as codec, quant_portable_gguf as layout
from heretic import quant_portable_swaps as swaps
from heretic.layer_stream import Checkpoint


A, B = "blk.0.attn_q.weight", "blk.1.attn_k.weight"
C, D = "blk.0.ffn_gate.weight", "blk.1.ffn_up.weight"
OTHER = "output_norm.weight"


def _report(kl, hits, long_kl=.3):
    def metrics(value):
        return dict(kl_divergence=value, positions=100, top1_matches=hits, top1_agreement_pct=hits)
    return dict(selection=dict(metrics=metrics(kl), sequences=2, token_ids_sha256="stable",
                               long_context_8192_plus=metrics(long_kl)))


class Run:
    def __init__(self, folder):
        self.work = folder
        self.gguf = layout.converter()[0]
        self.job = SimpleNamespace(state=dict(identity={"profile":"Q4_K_M"}))
        self.model = SimpleNamespace()
        self.plan = {A:"Q4_K", B:"Q6_K", OTHER:"F32", C:"Q4_K", D:"Q6_K"}
        self.protected = set()
        self.state = dict(done=[], quality=_report(.6, 50))
        self.by_layer = {0:[A,C], 1:[B,D]}
        self.names, self.paths, self.inventory, self.rows = {}, {}, {}, {}
        self.first = True
        self.accepted = []
        self.replies = [_report(.5,51), _report(.4,50)]
        gen = np.random.default_rng(1234)
        q = self.gguf.GGMLQuantizationType
        for key in self.plan:
            shape = (9,) if key == OTHER else (3,256)
            data = gen.normal(size=shape).astype(np.float32)
            info = SimpleNamespace(tensor=data, shape=shape, nbytes=data.nbytes, dtype=q.F32)
            self.inventory[key] = info
            if key != OTHER:
                types = {kind:dict(bytes=layout.size(self.gguf,info,kind),loss=loss,validation=loss)
                         for kind,loss in [("Q4_K",.1), ("Q6_K",.01)]}
                self.rows[key] = dict(shape=list(shape), types=types, group=layout.group(key))
        self.importance = {A:8., B:1., C:7., D:2.}

    def incumbent(self):
        return self.work / ("first.part" if self.first else "second.part")

    def candidate(self):
        return self.work / ("second.part" if self.first else "first.part")

    def score(self,path,tag,plan):
        check = self.gguf.GGUFReader(str(path))
        assert {t.name:t.tensor_type.name for t in check.tensors} == plan
        return self.replies.pop(0)

    def commit(self,tag,report,accepted,plan,**record):
        self.state["done"].append(tag)
        self.accepted.append(accepted)
        if accepted:
            self.state["quality"] = report
            self.plan.update(plan)
            self.first = not self.first

    def write(self):
        (self.work/"config.json").write_text('{"model_type":"toy"}')
        save_file({"x":torch.ones(3)},self.work/"model.safetensors")
        codec.setup(self.work, Checkpoint(self.work), self.work)
        (self.work/"measured-high.json").write_text(json.dumps(dict(rows=self.rows)))
        writer = self.gguf.GGUFWriter(self.incumbent(),"llama")
        for name,kind in self.plan.items():
            info = self.inventory[name]
            if name == OTHER:
                writer.add_tensor(name, info.tensor)
            else:
                fmt = self.gguf.GGMLQuantizationType[kind]
                encoded = codec.encode_native(torch.from_numpy(info.tensor),torch.ones(256),fmt)
                writer.add_tensor(name,encoded.reshape(3,-1),raw_dtype=fmt)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    def payloads(self):
        reader = self.gguf.GGUFReader(str(self.incumbent()))
        return {t.name:t.data.tobytes() for t in reader.tensors}


class PortableSwapsTests(TestCase):
    def test_decline_illegal_or_unprofitable_swap(self):
        with TemporaryDirectory() as tmp:
            run = Run(Path(tmp).resolve())
            def pair():
                return swaps._pair(run, run.rows, run.importance, "attention")
            self.assertEqual(pair(), (A,B))
            run.protected.add(B)
            self.assertIsNone(pair())
            run.protected.clear()
            run.importance[B] = 9.
            self.assertIsNone(pair())
            run.importance[B] = 1.
            run.rows[B]["types"]["Q6_K"]["bytes"] += 1
            with self.assertRaisesRegex(ValueError, "size"):
                pair()

    def test_byte_identical_neighbors_resume_and_selection(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            run = Run(Path(tmp).resolve())
            run.write()
            old = run.payloads()
            size = run.incumbent().stat().st_size
            swaps.reassign(run,run.importance)
            self.assertEqual(run.accepted, [True,False])
            self.assertEqual(run.plan, {A:"Q6_K",B:"Q4_K",C:"Q4_K",D:"Q6_K",OTHER:"F32"})
            self.assertEqual(size, run.incumbent().stat().st_size)
            new = run.payloads()
            self.assertEqual([k for k in old if old[k]!=new[k]], [A,B])
            swaps.reassign(run,run.importance)
            self.assertEqual(run.accepted, [True,False])
            self.assertEqual(run.payloads(),new)

    def test_holdout_rejects_long_context_loss_and_ties(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            run = Run(Path(tmp).resolve())
            run.write()
            before = run.incumbent().read_bytes()
            run.replies = [_report(.3, 88, .31), _report(.6, 85)]
            swaps.reassign(run,run.importance)
            self.assertEqual(run.accepted, [False,False])
            self.assertEqual(run.incumbent().read_bytes(), before)
