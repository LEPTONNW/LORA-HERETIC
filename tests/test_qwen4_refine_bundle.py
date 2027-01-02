# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiny CPU-only bundles exercise the same safetensors and GGUF writers as production."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from heretic import disk_guard, nvfp4_modes, quant_resume, quant_storage, quantization as q
from heretic import qwen4_gguf, qwen4_nvfp4 as nv, qwen4_refine_bundle as bundle
from heretic.layer_stream import Checkpoint
from heretic.project_paths import QUANT_TOOLS
from heretic.qwen4_pack import PLE, experts, pack


@skipUnless((QUANT_TOOLS/"llama.cpp-b12977"/"conversion"/"qwen4exp.py").is_file(),
            "Bundled Qwen4 GGUF converter required")
class RefinedBundleTests(TestCase):
    def setUp(self):
        self.root = root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.multiple(q, ROOT=root, QUANTIZATION=root/"exports", CACHE=root/"cache"))
        self.enterContext(patch.object(quant_resume, "HOME", root/"jobs"))
        self.enterContext(patch.object(nv, "ROOT", root))
        self.enterContext(patch.object(nv, "supported", return_value=True))
        self.gguf, text, vision = qwen4_gguf.converter()
        self.enterContext(patch.object(text, "set_gguf_parameters"))
        self.enterContext(patch.object(text, "set_vocab"))
        self.enterContext(patch.object(vision, "set_gguf_parameters"))
        src = root/"input"
        (src/"tokenizer-compat").mkdir(parents=True)
        (src/"tokenizer-compat"/"tokenizer.json").write_text("{}")
        (src/"layerwise-ara.json").write_text('{"trial":62}')
        cfg = dict(model_type="qwen4_moe", architectures=["Qwen4MoeForConditionalGeneration"],
                   text_config=dict(num_hidden_layers=2, hidden_size=64, moe_intermediate_size=64,
                                    num_experts=2, split_ngram_parts=2, mtp_num_hidden_layers=1,
                                    layer_types=["linear_attention", "full_attention"]),
                   vision_config=dict(num_heads=2, depth=1, hidden_size=64))
        nv._json(src/"config.json", cfg)
        g = torch.Generator().manual_seed(7)

        def fake(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.bfloat16)

        weights = {k+".weight": fake(64,64) for k in
                   ("mtp.fc_embedding", "mtp.fc_hidden", "lm_head", "model.visual.pos_embed")}
        for i in range(2):
            weights[f"{PLE}.shard_{i}.weight"] = fake(4,16)
        for prefix in (experts(0), experts(1), "mtp.layers.0.mlp.experts"):
            weights[prefix+".gate_up_proj"] = fake(2,128,64)
            weights[prefix+".down_proj"] = fake(2,64,64)
        save_file(weights, src/"model.safetensors")
        self.store = Checkpoint(src)
        name = nv._output_name("Trial", "W4A16")
        job = quant_resume.Job("a"*32, ["input", "NVFP4", name])
        nvfp4_modes.bind_mode(job, "W4A16")
        job.bind("input", "NVFP4", name, self.store.signature, "tok", job.folder,
                 nv.RECIPES["W4A16"], None)
        self.path = q.destination(name, "NVFP4")
        with patch.object(quant_storage, "_space", return_value=1<<40):
            nv._bundle(self.store, cfg, job, src, name, torch.device("cpu"), None)
        self.path.parent.mkdir(exist_ok=True)
        nv._publish(job, self.path.parent)
        self.parent = json.loads(self.path.with_suffix(".gguf.json").read_bytes())
        self.name = name+"-Refine16"
        self.job = self.new_job(self.parent, self.name, "b")
        self.details = dict(quality_mode="refine16", quality={"kl":0.5},
                            refinement=dict(previous_id=self.parent["id"]))
        self.expected = {}
        for i in range(2):
            for p in ("gate", "up", "down"):
                self.expected[i,p] = pack(fake(2,64,64))

    def new_job(self, parent, name, key):
        job = quant_resume.Job(key*32, ["--quality","refine16","input","NVFP4",name])
        nvfp4_modes.bind_mode(job, "W4A16")
        job.bind("input", "NVFP4", name, self.store.signature, "tok", job.folder,
                 bundle.ALLOCATOR, parent["id"])
        return job

    def expert(self, layer, proj, start, stop):
        return tuple(t[start:stop] for t in self.expected[layer, proj])

    def test_full_cli_uses_typed_parent_and_updated_scales(self):
        self._exercise_cli()

    def test_gguf_cli_preserves_serving_index(self):
        self._exercise_cli("gguf")

    def test_safetensors_cli_skips_gguf(self):
        self._exercise_cli("safetensors")

    def _exercise_cli(self, output=None):
        """Keep the CLI, job registry, actual page reader, serializer and GGUF converter."""
        from contextlib import nullcontext
        from heretic import qwen4_refine as wf

        def optimize(graph, job, folder, token, steps):
            self.assertEqual(steps,8)
            self.assertTrue(job.state["ara_protection"])
            self.assertEqual(token,self.parent["chat_tokenizer"])
            self.assertEqual(folder,self.path.with_suffix(""))
            job.save(kl_calibration=dict(steps=steps))
            return dict(best_slot=None,best_seals=[],best_tag="round-1-scale",best={},
                        updates=[],comparisons=[]),torch.full((2,3,2),.99)

        import hashlib
        digest=hashlib.sha256(self.path.with_suffix(".gguf.json").read_bytes()).hexdigest()
        args=["--quality","refine","--protect-ara",self.parent["id"],digest,self.path.stem]
        if output:
            args[3:3] = ["--refine-output", output]
        with (patch.object(q,"sources",return_value=[dict(folder="input",qwenNvfp4=True)]),
              patch("heretic.tui_status.in_use",return_value=False),
              patch("heretic.quant_repair._idle"),
              patch("heretic.trial_runtime.ensure_torch"),
              patch("heretic.qwen4_runtime.activate"),
              patch("heretic.quant_portable_capture.StreamingModel",
                    return_value=nullcontext(SimpleNamespace(device=torch.device("cpu"),blocks=[1,2]))),
              patch.object(quant_storage,"_space",return_value=1<<40),
              patch.object(torch.cuda,"is_available",return_value=True),
              patch.object(torch.cuda,"is_bf16_supported",return_value=True),
              patch.object(wf,"_optimize",side_effect=optimize),
              patch.dict("os.environ",{}),
              quant_resume.session(args) as argv):
            q._dispatch(argv)
        items=list(q.models())
        if output == "safetensors":
            self.assertEqual(len(items), 1)
            folder = self.path.with_name(self.path.stem+"-Refine")
            self.assertEqual(json.loads((folder/"heretic-nvfp4.json").read_bytes())["refine_output"], output)
            self.assertFalse(folder.with_suffix(".gguf").exists())
            self.assertNotEqual(q.refine_target(folder.name, "NVFP4").stem, folder.name)
            return
        self.assertEqual(len(items),2)
        item,path,record=next(x for x in items if x[0]["id"]!=self.parent["id"])
        if output == "gguf":
            self.assertFalse(item["nvfp4Refinable"])
            self.assertEqual(record["refine_output"], output)
            self.assertEqual(record["chat_tokenizer"], self.parent["chat_tokenizer"])
            self.assertFalse(path.with_suffix("").exists())
            self.assertTrue(path.with_name("mmproj-"+path.name).is_file())
            return
        self.assertTrue(item["nvfp4Refinable"])
        self.assertEqual(record["refinement"]["selected"],"round-1-scale")
        self.assertEqual(path.stem,self.path.stem+"-Refine")
        key=experts(1)+".1.down_proj.weight_scale_2"
        def scale(path):
            folder=path.with_suffix("")
            shard=json.loads((folder/"model.safetensors.index.json").read_bytes())["weight_map"][key]
            with safe_open(folder/shard,framework="pt") as src:
                return float(src.get_tensor(key))
        self.assertAlmostEqual(scale(path)/scale(self.path),.99,places=6)

    def test_single_formats_equal_dual_with_one_payload_less_and_resume(self):
        sizes, results = {}, {}
        for output, key in (("both","c"), ("gguf","d"), ("safetensors","e")):
            name = self.name+"-"+output
            job = self.new_job(self.parent, name, key)
            job.state["refine_output"] = output
            with patch.object(quant_storage, "reserve") as reserve:
                bundle.prepare(job, self.path, self.parent, name, scratch_bytes=123, store=self.store)
            sizes[output] = reserve.call_args.args[3]
            with patch.object(nv, "_publish", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                bundle.publish(job, self.path, self.parent, name, self.expert, self.details)
            job = quant_resume.Job(job.key)
            self.assertEqual(job.state["refine_output"], output)
            self.assertEqual(next(c for c in quant_resume.pending() if c["id"] == job.key)["refine_output"], output)
            self.assertEqual((job.folder/name).exists(), output != "gguf")
            self.assertEqual(job.path(name+".gguf").exists(), output != "safetensors")
            self.assertTrue(bundle.publish(job, self.path, self.parent, name, None, None))
            path = results[output] = q.destination(name, "NVFP4")
            self.assertEqual(path.with_suffix("").exists(), output != "gguf")
            self.assertEqual(path.with_suffix(".gguf.json").exists(), output != "safetensors")
            self.assertEqual(path.with_name("mmproj-"+path.name).exists(), output != "safetensors")
        for mode in ("gguf", "safetensors"):
            self.assertEqual(sizes["both"]-sizes[mode], self.parent["safetensors_bytes"])

        def tensors(path):
            return {t.name:t.data.tobytes() for t in self.gguf.GGUFReader(str(path)).tensors}
        for prefix in ("", "mmproj-"):
            self.assertEqual(*(tensors(p.with_name(prefix+p.name)) for p in (results["both"], results["gguf"])))
        def shards(path):
            return {p.name:nv.digest(p) for p in path.with_suffix("").glob("*.safetensors")}
        self.assertEqual(shards(results["both"]), shards(results["safetensors"]))
        self.assertEqual(nv.digest(self.path), self.parent["sha256"])

    def test_external_single_export_only_indexes_a_real_gguf(self):
        from heretic import quant_locations
        for output, key in (("safetensors","c"), ("gguf","d")):
            name = self.name+"-"+output
            job = self.new_job(self.parent, name, key)
            job.state["refine_output"] = output
            target = self.root/("new "+output)
            with (disk_guard.watch(self.fail, lambda msg:disk_guard.reply(str(target))),
                  patch.object(quant_storage, "_space", side_effect=lambda p:
                               1<<40 if p.is_relative_to(target) else 1<<30),
                  patch.object(quant_locations, "register", wraps=quant_locations.register) as register):
                bundle.prepare(job, self.path, self.parent, name, store=self.store)
                self.assertTrue(bundle.publish(job, self.path, self.parent, name, self.expert, self.details))
                if output == "safetensors":
                    register.assert_not_called()
                    self.assertTrue((target/name/"heretic-nvfp4.json").is_file())
                else:
                    path = target/(name+".gguf")
                    register.assert_called_once_with(path, "NVFP4")
                    record = json.loads(path.with_suffix(".gguf.json").read_bytes())
                    self.assertEqual(q.resolve_model(record["id"])[0], path)

    def test_external_dual_export_resume_and_second_generation(self):
        root = self.root/"다른 드라이브"
        requests = []
        def request(message):
            requests.append(message)
            disk_guard.reply(str(root))

        with (disk_guard.watch(self.fail, request),
              patch.object(quant_storage, "_space", side_effect=lambda folder:
                           1<<40 if folder.is_relative_to(root) else 1<<30)):
            bundle.prepare(self.job, self.path, self.parent, self.name,
                           scratch_bytes=5<<30, store=self.store)
        self.assertEqual(len(requests),1)
        self.assertGreater(requests[0]["bytes"],8<<30)
        self.assertEqual(self.job.folder.parent.parent, root)
        # Interrupt after sealing both formats. Resume must only rename the staged files.
        with patch.object(nv, "_publish", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            bundle.publish(self.job, self.path, self.parent, self.name, self.expert, self.details)
        resumed = quant_resume.Job(self.job.key)
        self.assertTrue(bundle.publish(resumed,self.path,self.parent,self.name,None,None))
        path = root/(self.name+".gguf")
        record = json.loads(path.with_suffix(".gguf.json").read_bytes())
        self.assertEqual(record["quality_mode"], "refine16")
        self.assertEqual(record["refinement"], self.details["refinement"])
        self.assertEqual(q.resolve_model(record["id"])[0], path)
        self.assertEqual(nv.digest(self.path), self.parent["sha256"])
        self.assertTrue((root/("mmproj-"+path.name)).is_file())
        dest = path.with_suffix("")
        self.assertEqual((dest/"layerwise-ara.json").read_bytes(), b'{"trial":62}')
        index = json.loads((dest/"model.safetensors.index.json").read_bytes())["weight_map"]
        for file in set(index.values()):
            with safe_open(dest/file, "pt") as sf, safe_open(self.path.with_suffix("")/file, "pt") as old:
                for key in sf.keys():
                    data = sf.get_tensor(key)
                    if key.startswith("model.language_model.layers.") and ".mlp.experts." in key:
                        _,_,_,i,_,_,j,p,suffix = key.split(".")
                        a,b,c = self.expected[int(i),p.removesuffix("_proj")]
                        ref = {"weight":a[int(j)],"weight_scale":b[int(j)],
                               "weight_scale_2":c[int(j)],"input_scale":torch.tensor(1.)}[suffix]
                    else:
                        ref = old.get_tensor(key)
                    self.assertTrue(torch.equal(data.float(),ref.float()), key)

        def payload(p):
            reader = self.gguf.GGUFReader(str(p))
            return {t.name:t.data.tobytes() for t in reader.tensors}
        previous, current = payload(self.path), payload(path)
        self.assertEqual(previous.keys(), current.keys())
        self.assertEqual({k for k in current if current[k]!=previous[k]},
                         {f"blk.{i}.ffn_{p}_exps.{k}" for i,p in self.expected for k in ("weight","scale")})
        name = "Trial-NVFP4-W4A16-2-Refine16"
        with patch.object(quant_storage, "_space", return_value=1<<40):
            bundle.prepare(self.new_job(record,name,"c"), path, record, name, store=self.store)

    def test_reject_corruption_and_existing_outputs(self):
        with patch.object(quant_storage,"_space",return_value=1<<40):
            q.destination(self.name,"NVFP4").write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                bundle.prepare(self.job,self.path,self.parent,self.name,store=self.store)
            name = "other"
            job = self.new_job(self.parent,name,"d")
            shard = next(self.path.with_suffix("").glob("*.safetensors"))
            with shard.open("r+b") as f:
                f.seek(-1, 2)
                byte = f.read(1)[0]
                f.seek(-1, 2)
                f.write(bytes([byte^1]))
            with self.assertRaisesRegex(ValueError,"checksum"):
                bundle.prepare(job,self.path,self.parent,name,store=self.store)
            self.assertEqual(q.destination(self.name,"NVFP4").read_bytes(), b"existing")

    def test_resume_incomplete_shard_reuses_sealed_experts(self):
        with patch.object(quant_storage,"_space",return_value=1<<40):
            bundle.prepare(self.job,self.path,self.parent,self.name,store=self.store)

            def partial(i, proj, start, stop):
                if i == 1:
                    raise KeyboardInterrupt
                return self.expert(i,proj,start,stop)

            with self.assertRaises(KeyboardInterrupt):
                bundle.publish(self.job,self.path,self.parent,self.name,partial,self.details)
            self.assertFalse(q.destination(self.name,"NVFP4").exists())
            restored = quant_resume.Job(self.job.key)
            self.assertEqual(len(restored.state["completed_files"]),2)
            bundle.prepare(restored,self.path,self.parent,self.name,store=self.store)

            def remaining(i, proj, start, stop):
                self.assertEqual(i,1)
                return self.expert(i,proj,start,stop)

            self.assertTrue(bundle.publish(restored,self.path,self.parent,self.name,remaining,self.details))
            self.assertTrue(q.destination(self.name,"NVFP4").is_file())
            self.assertEqual(nv.digest(self.path), self.parent["sha256"])
