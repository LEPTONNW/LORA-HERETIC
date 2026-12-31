# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from heretic import quant_resume, quantization, qwen4_nvfp4 as nv
from heretic.layer_stream import Checkpoint
from heretic.qwen4_pack import BASE, CHUNK, PLE, experts, header, pack, plan, table_scale, write_shard


def config():
    return {"model_type": "qwen4_moe", "text_config": dict(
        hidden_size=2048, num_hidden_layers=40, num_experts=256, num_experts_per_tok=8,
        moe_intermediate_size=512, hc_count=4, split_ngram_parts=128, ple_layer_ids=[2],
        layer_types=(["linear_attention"]*3+["full_attention"])*10)}


class Qwen4Nvfp4Tests(TestCase):
    def test_catalog_and_dispatch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            data = root/"output"/"trial"
            data.mkdir(parents=True)
            (data/"config.json").write_text(json.dumps(config()))
            (data/"model.safetensors.index.json").touch()
            (data/"layerwise-ara.json").write_text('{"trial":62}')
            with (patch.multiple(quantization, ROOT=root, MODEL=root/"models", OUTPUT=root/"output"),
                  patch("heretic.tui_status.in_use", return_value=False),
                  patch.object(nv, "export") as export):
                # Absence of the special dual-export tokenizer no longer hides the input.
                item, = quantization.sources()
                self.assertTrue(item["portable"])
                self.assertNotIn("qwenNvfp4",item)
                (data/"tiktoken.model").touch()
                item, = quantization.sources()
                self.assertTrue(item["qwenNvfp4"])
                self.assertEqual(item["name"], "Qwen4-35B-A3B-Heretic-Trial-062")
                for profile in ("GSQ", "IQ3_S", "Q8_0"):
                    with patch("heretic.quant_portable.run") as generic:
                        quantization.run(item["folder"], profile, item["name"])
                        self.assertEqual(generic.call_args.args[:2], (item["folder"], profile))
                export.assert_not_called()
                quantization._dispatch([item["folder"], "NVFP4", item["name"]])
                export.assert_called_once_with("output/trial", item["name"])
                (data/"config.json").write_text(json.dumps(dict(config(), quantization_config={"bits":4})))
                self.assertEqual(quantization.sources(), [])

    def test_config_and_no_global_quantization(self):
        cfg, hf = nv.configs(config())
        self.assertFalse(nv.supported(cfg))
        q = cfg["quantization_config"]
        self.assertEqual(hf["quantization"]["quantized_layers"], q["quantized_layers"])
        self.assertEqual(len(q["quantized_layers"]), 41)
        self.assertEqual(q["quantized_layers"][PLE], {"quant_algo":"FP8"})
        self.assertEqual(q["quantized_layers"][experts(39)], dict(quant_algo="NVFP4", group_size=16))
        self.assertIn(BASE+".layers.39.self_attn*", q["ignore"])
        self.assertIn(BASE+".layers.1.mlp.shared_expert*", q["ignore"])
        self.assertIn("mtp*", q["ignore"])
        self.assertIn("model.visual*", q["ignore"])

    def test_fp4_levels_nibble_order_ties_and_zero_blocks(self):
        x = torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6])
        ties = torch.tensor([.25,.75,1.25,1.75,2.5,3.5,5.,6.]*2)
        w = torch.stack([x, ties, torch.zeros_like(x)])[None,:,:]
        data, local, scale = pack(w)
        self.assertEqual(data[0,0].tolist(), [0x10,0x32,0x54,0x76,0x90,0xba,0xdc,0xfe])
        self.assertEqual(data[0,1].tolist(), [0x20,0x42,0x64,0x76]*2)
        self.assertEqual(data[0,2].sum(), 0)
        self.assertAlmostEqual((local[0,0].float()*scale[0]).item(), 1.)
        self.assertEqual(pack(w*0)[2].item(), 1)
        with self.assertRaises(ValueError):
            pack(w*float("nan"))

    def test_streaming_keeps_nonexpert_bytes_and_correct_scales(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = dict(num_hidden_layers=2, hidden_size=64, moe_intermediate_size=64,
                        num_experts=2, split_ngram_parts=2)
            (root/"config.json").write_text(json.dumps(dict(text_config=text, model_type="qwen4_moe")))
            values = {"mtp.layers.0.mlp.experts.down_proj": torch.ones(2,64,64,dtype=torch.bfloat16),
                      BASE+".layers.1.mlp.shared_expert.down_proj.weight": torch.randn(64,64,dtype=torch.bfloat16),
                      BASE+".layers.1.ple.ple_embedding.layer_multipliers": torch.tensor([2**46+13])}
            for i in range(2):
                values[experts(i)+".gate_up_proj"] = torch.randn(2,128,64,dtype=torch.bfloat16)
                values[experts(i)+".down_proj"] = torch.randn(2,64,64,dtype=torch.bfloat16)
                values[f"{PLE}.shard_{i}.weight"] = torch.full((4,16), i+1,dtype=torch.bfloat16)
            save_file(values, root/"model.safetensors")
            groups = plan(Checkpoint(root).entries, text)
            device = torch.device("cpu")
            s = table_scale(groups[0], device, bytearray(CHUNK))
            inputs = [[.125,.25],[.5,1.]]
            out = {}
            for i, group in enumerate(groups):
                path = root/f"test-{i}.safetensors"
                layout, _ = header(group)
                write_shard(path, group, layout, device, inputs, s, lambda: None)
                with safe_open(path, framework="pt") as source:
                    out.update({k:source.get_tensor(k).clone() for k in source.keys()})
            self.assertAlmostEqual(out[PLE+".weight_scale"].item(), 2/448)
            self.assertEqual(out[PLE+".shard_0.weight"].float()[0,0].item(), 224)
            for k in values.keys() & out.keys():
                if not k.startswith(PLE):
                    self.assertTrue(torch.equal(values[k],out[k]))
            self.assertEqual(out[experts(1)+".0.gate_proj.input_scale"].item(), .5)
            self.assertEqual(out[experts(0)+".1.down_proj.input_scale"].item(), .25)
            self.assertEqual(out[experts(0)+".0.up_proj.weight_scale_2"].ndim, 0)
            self.assertEqual(out[experts(1)+".1.down_proj.weight_scale"].dtype, torch.float8_e4m3fn)
            self.assertTrue(torch.equal(out[experts(1)+".0.gate_proj.weight"],
                                        pack(values[experts(1)+".gate_up_proj"])[0][0,:64]))

    def test_resume_checks_collisions_and_corruption(self):
        with TemporaryDirectory() as tmp, patch.object(quant_resume,"HOME",Path(tmp).resolve()/"jobs"):
            target = Path(tmp).resolve()
            job = quant_resume.Job("c"*32, ["models","NVFP4","test"])
            job.bind("models","NVFP4","test","hash","tokenizer",job.folder,nv.RECIPE,None)
            file = job.path("test.gguf")
            file.write_bytes(b"abc")
            nv._seal(job,file)
            job = quant_resume.Job(job.key)
            self.assertTrue(nv._verified(job,file))
            job.save(publish_nvfp4={file.name:{".":nv.digest(file)}})
            final = target/file.name
            final.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                nv._publish(job,target)
            self.assertEqual(final.read_bytes(), b"existing")
            final.rename(target/"other.gguf")
            nv._publish(job,target)
            nv._publish(job,target)
            self.assertEqual(final.read_bytes(), b"abc")
            final.write_bytes(b"def")
            with self.assertRaises(ValueError):
                nv._publish(job,target)
