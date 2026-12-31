# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from heretic import nvfp4_modes, quant_resume, quantization, qwen4_gguf, qwen4_nvfp4 as nv
from heretic.layer_stream import Checkpoint
from heretic.project_paths import QUANT_TOOLS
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
                for mode in ("W4A4", "W4A8", "W4A16"):
                    name = item["name"]+"-NVFP4-"+mode
                    quantization._dispatch(["--nvfp4-mode", mode, item["folder"], "NVFP4", name])
                    export.assert_called_with("output/trial", name, nvfp4_mode=mode)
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

    def test_mode_names_recipes_and_weight_only_configs(self):
        self.assertEqual(nv.RECIPE, "qwen4-35b-a3b-w4a4-ple8-v1")
        self.assertEqual(nv._output_name("Trial-NVFP4", None), "Trial-NVFP4")
        self.assertFalse(nv.is_recipe("other-nvfp4"))
        for mode in ("W4A4", "W4A8", "W4A16"):
            with self.subTest(mode=mode):
                recipe = f"qwen4-35b-a3b-{mode.lower()}-ple8-v1"
                self.assertTrue(nv.is_recipe(recipe))
                name = "Trial-NVFP4-"+mode
                for supplied in ("Trial", "Trial-NVFP4", name):
                    self.assertEqual(nv._output_name(supplied, mode), name)
                cfg, hf = nv.configs(config(), mode)
                self.assertEqual(cfg["nvfp4_mode"], mode)
                self.assertEqual(hf["nvfp4_mode"], mode)
                q = cfg["quantization_config"]
                self.assertEqual(hf["quantization"]["quantized_layers"], q["quantized_layers"])
                group = q["config_groups"]["group_0"]
                self.assertEqual(group["weights"]["num_bits"], 4)
                algo = "NVFP4" if mode == "W4A4" else "W4A16_NVFP4"
                self.assertEqual(q["quantized_layers"][experts(39)]["quant_algo"], algo)
                self.assertEqual(group["input_activations"], group["weights"] if mode == "W4A4" else None)
        for invalid in ("w4a8", "W4A6", "", False):
            with self.assertRaises(ValueError):
                nv.export("unused", "Trial", nvfp4_mode=invalid)
        with self.assertRaises(ValueError):
            nv._output_name("Trial-NVFP4-W4A4", "W4A8")

    @skipUnless((QUANT_TOOLS/"llama.cpp-b12977"/"conversion"/"qwen4exp.py").is_file(),
                "Bundled Qwen4 GGUF converter required")
    def test_cpu_dual_export_mode_metadata_weights_and_publication_resume(self):
        self._cpu_bundle(False)

    @skipUnless((QUANT_TOOLS/"llama.cpp-b12977"/"conversion"/"qwen4exp.py").is_file(),
                "Bundled Qwen4 GGUF converter required")
    def test_external_dual_export_and_resume(self):
        self._cpu_bundle(True)

    def _cpu_bundle(self, redirect):
        from heretic import disk_guard, quant_storage
        # Tiny synthetic experts, PLE, MTP and vision. Exercise the real shard
        # writer, b12977 repacker and GGUF reader without a model or tokenizer.
        gguf, text, vision = qwen4_gguf.converter()
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        src = root/"input"
        (src/"tokenizer-compat").mkdir(parents=True)
        (src/"tokenizer-compat"/"tokenizer.json").write_text("{}")
        cfg = dict(model_type="qwen4_moe", architectures=["Qwen4MoeForConditionalGeneration"],
                   text_config=dict(num_hidden_layers=2, hidden_size=64, moe_intermediate_size=64,
                                    num_experts=2, split_ngram_parts=2, mtp_num_hidden_layers=1,
                                    layer_types=["linear_attention", "full_attention"]),
                   vision_config=dict(num_heads=2, depth=1, hidden_size=64))
        nv._json(src/"config.json", cfg)

        def fake(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16)

        weights = {name+".weight": fake(64,64) for name in
                   ("mtp.fc_embedding", "mtp.fc_hidden", "lm_head", "model.visual.pos_embed")}
        for i in range(2):
            weights[f"{PLE}.shard_{i}.weight"] = fake(4,16)
        for prefix in (experts(0), experts(1), "mtp.layers.0.mlp.experts"):
            weights[prefix+".gate_up_proj"] = fake(2,128,64)
            weights[prefix+".down_proj"] = fake(2,64,64)
        save_file(weights, src/"model.safetensors")
        store = Checkpoint(src)
        self.enterContext(patch.object(quant_resume, "HOME", root/"jobs"))
        self.enterContext(patch.multiple(quantization, ROOT=root, QUANTIZATION=root/"exports", CACHE=root/"cache"))
        self.enterContext(patch.object(nv, "ROOT", root))
        self.enterContext(patch.object(text, "set_gguf_parameters"))
        self.enterContext(patch.object(text, "set_vocab"))
        self.enterContext(patch.object(vision, "set_gguf_parameters"))
        calibrated = self.enterContext(patch("heretic.qwen4_calibration.calibrate",
                                             return_value=[[.125,.25], [.5,.75]]))
        payloads = []
        external = root/"저장 폴더"/"NVFP4"
        asked = []
        if redirect:
            def request(payload):
                asked.append(payload)
                disk_guard.reply(str(external))

            self.enterContext(disk_guard.watch(self.fail, request))
            self.enterContext(patch.object(quant_storage, "_space", side_effect=lambda p:
                                          32 * 2**30 if p.is_relative_to(external) else 2 * 2**30))
        for i, mode in enumerate((None, "W4A4", "W4A8", "W4A16")):
            name = nv._output_name("Trial", mode)
            flags = ["--nvfp4-mode", mode] if mode else []
            job = quant_resume.Job(str(i)*32, [*flags, "input", "NVFP4", name])
            nvfp4_modes.bind_mode(job, mode)
            job.bind("input", "NVFP4", name, store.signature, "tok", job.folder, nv.RECIPES[mode or "W4A4"], None)
            ids = torch.arange(4) if mode in (None, "W4A4") else None
            nv._bundle(store, cfg, job, src, name, torch.device("cpu"), ids)
            if redirect:
                self.assertEqual(job.folder.parent.parent, external)
                self.assertEqual(job.path("state.json").parent, root/"jobs"/job.key)
                self.assertEqual(quant_resume.pending()[0]["output_dir"], str(external))
                self.assertEqual(asked[-1]["kind"], "output")
                self.assertEqual(asked[-1]["profile"], "NVFP4")
                self.assertEqual(len(list(quantization.models())), i)
            other = "W4A8" if mode != "W4A8" else "W4A16"
            with patch.object(quant_resume, "active", quant_resume.Job(job.key)):
                with self.assertRaises(ValueError):
                    nv.export("input", "Trial", nvfp4_mode=other)
                self.assertTrue(nv.export("input", name, nvfp4_mode=mode))
            path = (external/(name+".gguf") if redirect else quantization.destination(name, "NVFP4"))
            record = json.loads(path.with_suffix(".gguf.json").read_bytes())
            self.assertEqual(quantization.resolve_model(record["id"])[0], path)
            self.assertEqual(nv.catalog_record(path, record).get("nvfp4_mode"), mode)
            with self.assertRaises(ValueError):
                nv.catalog_record(path, dict(record, nvfp4_mode=other))
            self.assertEqual(record["calibration"]["tokens"], 4 if ids is not None else 0)
            self.assertTrue(path.with_name("mmproj-"+path.name).is_file())
            for asset in ("heretic-nvfp4.json", "config.json", "hf_quant_config.json"):
                self.assertEqual(json.loads((path.with_suffix("")/asset).read_bytes()).get("nvfp4_mode"), mode)
            reader = gguf.GGUFReader(str(path))
            tag = reader.fields.get("heretic.nvfp4_mode")
            self.assertEqual(tag.contents() if tag else None, mode)
            if ids is not None:
                self.assertNotIn("general.tensor_extra.prec_a4", reader.fields)
            else:
                self.assertEqual(reader.fields["general.tensor_extra.prec_a4"].contents(), [False]*6)
                self.assertTrue(all((t.data == 1).all() for t in reader.tensors if t.name.endswith(".input_scale")))
            payloads.append({t.name:t.data.tobytes() for t in reader.tensors if not t.name.endswith(".input_scale")})
            self.assertEqual(payloads[0], payloads[-1])
            del reader, tag
        self.assertEqual(calibrated.call_count, 2)
        self.assertEqual(len(asked), 4 if redirect else 0)
        self.assertEqual({item["nvfp4_mode"] for item, _, _ in quantization.models()}, {None, *nv.RECIPES})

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
