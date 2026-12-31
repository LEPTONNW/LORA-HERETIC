# SPDX-License-Identifier: AGPL-3.0-or-later
import copy
import gc
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from heretic import quant_portable as portable
from heretic import quant_portable_encode as codec
from heretic import quant_portable_gguf as layout
from heretic import quant_portable_graph as graph
from heretic import quant_portable_train as train
from heretic.layer_stream import Checkpoint
from heretic.quant_portable_capture import StreamingModel
from heretic.quant_portable_eval import Run, _frozen
from tests.test_quant_portable_native import Job, toy


class TrainingTests(unittest.TestCase):
    def test_tiny_kl(self):
        with TemporaryDirectory() as base:
            self.exercise(Path(base))
            gc.collect()

    def exercise(self,folder):
        torch.manual_seed(22)
        _,cfg,state=toy("Qwen2")
        state["lm_head.weight"]=torch.randn(64,256).bfloat16()*.02
        save_file(state,folder/"model.safetensors")
        (folder/"config.json").write_text(json.dumps(cfg))
        store = Checkpoint(folder)
        job=Job(folder)
        gguf=layout.converter()[0]
        codec.setup(folder,store,folder)
        model=layout.prepare(folder,store,cfg,folder/"model.gguf","train")
        inventory={k:copy.copy(t) for k,t in model.gguf_writer.tensors[0].items()}
        names=layout.origins(model,store)
        plan={k:layout.choices(k,t,"Q8_0")[0] for k,t in inventory.items()}
        links=graph.routes(model,store,names,inventory,plan)
        model.set_vocab=lambda: model.gguf_writer.add_tokenizer_model("none")
        expected=portable._encode(model,gguf,inventory,plan,names,{},"Q8_0","fast",job,folder)
        tmp=job.path("publish.part")
        with StreamingModel(folder,store,"cpu") as runtime:
            run=Run(folder,runtime,model,inventory,names,{},folder,tmp,plan,links,job,"hash",set())
            weights=run.weights(tmp)
            key=next(k for k in links if k in store.entries)
            source=runtime.weight(key)
            reference=weights(key,source)
            runtime.transform=weights
            with patch.object(type(store.entries[key]),"load",side_effect=AssertionError("redundant BF16 read")):
                self.assertTrue(torch.equal(runtime.weight(key),reference))
            runtime.transform=None
            windows=train.Windows(torch.randint(0,64,(2,16)),2,2048,torch.device("cpu"))
            args=(run,"test",weights,windows,0,2,"Scale")
            gains,importance,losses=train._train(*args)
            self.assertTrue(importance and max(importance.values())>0)
            self.assertTrue(all(math.isfinite(item["kl"]) for item in losses))
            self.assertTrue(any((v!=1.).any() for v in gains.values()))
            with patch.object(train,"_gradient_batch",side_effect=AssertionError("unexpected replay")):
                replay=train._train(*args)
            self.assertEqual(importance,replay[1])
            train._apply_scales(run,weights,gains)
            layout.verify(run.candidate(),expected)
            self.assertNotEqual(train._digest(run.candidate()),train._digest(tmp))
            del weights

    def test_ara_protection(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)
            (path/"layerwise-ara.json").write_text(json.dumps({"plan":{"layers":[{"slot":0},{"slot":-1,"mode":"attn"}]}}))
            keys={"blk.1.ssm_out.weight": ["model.layers.1.linear_attn.out_proj.weight"],
                  "blk.1.ffn_down.weight":["model.layers.1.mlp.down_proj.weight"]}
            self.assertEqual(_frozen(path,keys,True),{"blk.1.ssm_out.weight"})
            self.assertFalse(_frozen(path,keys,False))

    def test_reference_protects_explicit_matrices(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            keys = {"token_embd.weight": ["model.embed_tokens.weight"],
                    "blk.1.ple_value.weight": ["model.layers.1.ple.value_proj.weight"],
                    "blk.1.ffn_down_exps.weight": ["model.layers.1.mlp.experts.down_proj"],
                    "output.weight": ["lm_head.weight"]}
            plan = dict(kind="external_lora", edited_tensors=[v[0] for k,v in keys.items() if k!="output.weight"])
            (path/"layerwise-ara.json").write_text(json.dumps(dict(plan=plan)))
            self.assertEqual(_frozen(path,keys,True),set(keys)-{"output.weight"})
            del keys["token_embd.weight"]
            with self.assertRaises(ValueError):
                _frozen(path,keys,True)
