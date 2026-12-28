# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiny synthetic 60-layer layout with real GGML codecs. No model or Trial data."""
import ctypes
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from heretic import trial_pair as pair, trial_export, trial_gguf as tg, trial_llama
from heretic.layer_stream import Checkpoint
from heretic.project_paths import QUANT_TOOLS


class PairTests(TestCase):
    def setUp(self):
        root = QUANT_TOOLS/"llama.cpp-b12977"/"gguf-py"
        dlls = QUANT_TOOLS/"bin-b12977"
        if not (root/"gguf").is_dir() or not (dlls/"ggml-base.dll").is_file():
            self.skipTest("Install the packaged GGUF codecs")
        self.enterContext(patch.object(sys, "path", [str(root), *sys.path]))
        import gguf
        from gguf.gguf_writer import WriterState

        with os.add_dll_directory(str(dlls)):
            self.gg = ctypes.CDLL(str(dlls/"ggml-base.dll"))
        self.enterContext(patch.object(trial_llama, "libraries", return_value=(None,self.gg)))
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.folder = self.root/"models"
        self.folder.mkdir()
        self.enterContext(patch.object(tg,"PROJECT",self.root))

        names = {pair.PREFIX+"embed_tokens.weight":"token_embd.weight"}
        for i in range(60):
            for a,b in [("self_attn.o_proj","attn_output"),("self_attn.q_proj","attn_q"),
                        ("self_attn.k_proj","attn_k"),("self_attn.v_proj","attn_v"),
                        ("mlp.down_proj","ffn_down"),("mlp.up_proj","ffn_up"),("mlp.gate_proj","ffn_gate")]:
                if i%6==5 and b=="attn_v":
                    continue
                names[f"{pair.PREFIX}layers.{i}.{a}.weight"] = f"blk.{i}.{b}.weight"
        for i in range(421):
            names[f"{pair.PREFIX}norm{i}.weight"] = f"blk.{i%60}.norm{i}.weight"
        rng = torch.Generator().manual_seed(21)
        weights = {k:torch.randn((256,) if ".norm" in k else (2,256), generator=rng).bfloat16()
                   for k in names}
        weights["vision.weight"] = torch.randn(2,4,generator=rng).bfloat16()
        save_file(weights,self.folder/"model.safetensors")
        (self.folder/"config.json").write_text("{}")
        self.store = Checkpoint(self.folder)
        self.stream = NS(store=self.store,layers=range(60),cache=NS(safe_mode=True))
        self.gguf = gguf

        class Converter:
            def __init__(self, folder, kind, path, **kwargs):
                self._source_tensor_names = names
                self.gguf_writer = gguf.GGUFWriter(path,"gemma4")
                self.gguf_writer.add_file_type(int(kind))

            def prepare_tensors(self):
                for k,v in names.items():
                    dtype = (gguf.GGMLQuantizationType.F32 if weights[k].ndim==1
                             else gguf.GGMLQuantizationType.BF16)
                    self.gguf_writer.add_tensor_info(v,tuple(weights[k].shape),np.dtype("<u2"),
                                                     weights[k].nbytes,raw_dtype=dtype)
                self.gguf_writer.add_tensor("rope_freqs.weight",np.ones(256,dtype="<f4"))

            def prepare_metadata(self, **kwargs):
                pass

            def map_tensor_name(self,k):
                return k

            def norm_shift(self,k):
                return 0
        self.enterContext(patch.object(tg,"_tools",return_value=(gguf,Converter,WriterState)))

    def test_both_merged_exports_restore_and_reuse(self):
        for fmt in ["NVFP4","Q4_K_M","Q6_K","Q8_0","Q5_K_M"]:
            with self.subTest(fmt=fmt):
                self.check_format(fmt)

    def check_format(self,fmt):
        dest = self.root/("out-"+fmt)
        key = pair.PREFIX+"layers.0.self_attn.o_proj.weight"
        a = NS(weight=torch.full((1,256),.25))
        b = NS(weight=torch.ones(2,1))
        proj = NS(lora_A={"default":a},lora_B={"default":b},scaling={"default":1.})
        self.stream.projections = {key:proj}
        self.stream.save_merged = lambda folder,limit,**kw: self.store.export(folder,limit,{key:proj},**kw)
        fake_kl = NS(name="KL",scorer=NS(prompts=[],settings=NS(model_dump=lambda **kw:{"prompts":{}})))
        model = NS(layer_stream=self.stream,settings=NS(trial_format=fmt,max_shard_size=1024**2),
                   tokenizer=NS(save_pretrained=lambda p:None),processor=None)
        evaluator = NS(model=model,layerwise_kl=lambda:fake_kl)
        trial = NS(user_attrs={"index":96,"scores":[dict(name="KL",score={"value":.1})]})
        with (self.root/(fmt+".gguf")).open("x+b") as f:
            packed = tg.write_base(self.stream,self.gg,f,fmt)
            base = None,f,packed
            with self.assertRaises(ValueError):
                pair.trial_entries(self.store,base,fmt,"bad hash",dest)
            with patch.object(pair.shutil, "disk_usage", return_value=NS(free=0)):
                with self.assertRaisesRegex(OSError, "0.00 GiB"):
                    pair.trial_entries(self.store,base,fmt,packed.digest,dest)
            self.assertFalse(dest.exists())
            with patch.object(trial_export,"_measure",return_value=.1):
                stats = trial_export.save_trial(evaluator,trial,dest,base,packed.digest)
            (dest/"layerwise-ara.json").write_text(json.dumps(dict(trial=96,refusal_precision=fmt,
                                                                    export_kl=stats)))
            merged = Checkpoint(dest)
            unchanged, meta = pair.paired_source(merged,lambda:self.gg)
            self.assertEqual(meta["repacked"],[key])
            self.assertEqual(len(unchanged),410)
            self.assertNotIn(key,unchanged)
            self.assertEqual(meta["precision"],fmt)
            for name in [pair.PREFIX+"embed_tokens.weight",
                         pair.PREFIX+"layers.1.mlp.up_proj.weight"]:
                item = unchanged[name]
                ref = merged.entries[name].load(torch.device("cpu"),torch.bfloat16,None)
                result = item.load(torch.device("cpu"),torch.bfloat16,None)
                torch.testing.assert_close(result,ref,rtol=0,atol=0)
                with item.reader() as reader:
                    reader.seek(item.offset+13)
                    self.assertEqual(reader.read(257),ref.view(torch.uint8).numpy().tobytes()[13:270])
            # Compare with the previous restore path independently.
            from io import BytesIO
            import hashlib
            old = BytesIO()
            trial_export._unpack(self.gg,f,packed.weights[key],self.store.entries[key],old,hashlib.sha256())
            before = torch.frombuffer(bytearray(old.getvalue()),dtype=torch.bfloat16).view(2,256)
            bf = merged.entries[key].load(torch.device("cpu"),torch.bfloat16,None)
            torch.testing.assert_close(bf,before+.25,rtol=0,atol=0)
            target = dest/meta["name"]
            rd = self.gguf.GGUFReader(target)
            tensor = next(t for t in rd.tensors if t.name=="blk.0.attn_output.weight")
            p = packed.weights[key]
            f.seek(p.offset)
            self.assertNotEqual(tensor.data.tobytes(),f.read(p.length))
            self.assertEqual(tensor.tensor_type.name,p.kind)
            del tensor, rd
            with target.open("r+b") as bad:
                bad.write(b"!")
            with self.assertRaisesRegex(ValueError,"checksum"):
                pair.paired_source(merged,lambda:self.gg)

    def test_existing_bf16_only(self):
        self.assertEqual(pair.paired_source(self.store,None),({},None))

    def test_history_export_without_inference_backend(self):
        from heretic import history_export, trial_engine
        from heretic.layer_stream import AdapterFactors

        target = self.root / "history"
        target.mkdir()
        key = pair.PREFIX + "layers.0.self_attn.o_proj.weight"
        projections = {key: AdapterFactors(torch.full((1, 256), .25), torch.ones(2, 1))}
        with (self.root / "reference.gguf").open("x+b") as file:
            packed = tg.write_base(self.stream, self.gg, file, "NVFP4")
        events = []
        with (patch.object(trial_engine, "PROJECT", self.root),
              patch.object(tg, "TOOLS", QUANT_TOOLS),
              patch.object(tg, "CUDA", self.root / "missing-cuda"),
              patch.object(tg, "RUNTIME", self.root / "missing-runtime"),
              patch.dict(os.environ),
              patch.object(trial_llama, "libraries", side_effect=AssertionError("GPU backend"))):
            os.environ.pop("HERETIC_CHAT_CUDA", None)
            info = history_export.save_merged(target, self.store, projections, 2**20, "NVFP4",
                                              packed.digest, 8, lambda phase, **kw: events.append(phase))
        self.assertEqual(info["repacked"], [key])
        self.assertEqual(info["reused"], 410)
        self.assertEqual(info["signature"], Checkpoint(target).signature)
        self.assertTrue((target / info["name"]).is_file())
        self.assertTrue({"weights", "base", "pair", "verify"} <= set(events))
