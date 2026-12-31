# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file, load_file

from heretic import quant_resume, quantization as q
from heretic import quant_portable_gguf as layout
from heretic.quant_portable_format import restore

FAMILIES = """Qwen DeepSeek Gemma GLM Kimi MiniMax Nemotron Mistral Muse Inkling MiMo Hunyuan ERNIE
Step LongCat Ling Ring Ming LLaDA MiniCPM Granite Phi OLMo LFM Command Aya Jamba Ergo Hydra Apertus
Trinity Sarvam Jais Rakuten_AI Beam Nanbeige SEA-LION Youtu WeVis Penguin-VL Bolmo Olmicro
DiffusionGemma Fara North""".split()


class PortableJobs(unittest.TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        root = self.root = Path(ctx.enter_context(tempfile.TemporaryDirectory())).resolve()
        for key,value in dict(ROOT=root,MODEL=root/"models",OUTPUT=root/"output",
                              QUANTIZATION=root/"quantization", CACHE=root/"cache").items():
            ctx.enter_context(patch.object(q,key,value))
        ctx.enter_context(patch.object(quant_resume,"HOME",root/"jobs"))
        ctx.enter_context(patch("heretic.tui_status.in_use",return_value=False))
        self.folder = q.MODEL
        self.folder.mkdir()
        (q.OUTPUT).mkdir()
        self.cfg = {"model_type":"localcustom","architectures":["LocalCustomForCausalLM"]}
        (self.folder/"config.json").write_text(json.dumps(self.cfg))
        rng = torch.Generator().manual_seed(77)
        self.weights = {
            "model.layers.0.mlp.up_proj.weight":torch.randn(4,256,generator=rng).bfloat16(),
            "model.layers.0.mlp.down_proj.weight":torch.randn(4,256,generator=rng).bfloat16(),
            "model.layers.1.experts.weight":torch.randn(2,4,256,generator=rng).bfloat16(),
            "model.ln.weight":torch.ones(256),
            "narrow.weight":torch.ones(3,17,dtype=torch.bfloat16),
        }
        save_file(self.weights,self.folder/"model.safetensors")
        ctx.enter_context(patch("heretic.quant_portable_capture.capture",return_value=({},dict(available=False,reason="synthetic"))))
        ctx.enter_context(patch("torch.cuda.is_available",return_value=False))

    def test_every_family_without_an_allowlist(self):
        for family in FAMILIES:
            folder = q.OUTPUT/family
            folder.mkdir()
            (folder/"config.json").write_text(json.dumps({"model_type":family,"architectures":[family+"FamilyFixture"]}))
            (folder/"model.safetensors").write_bytes((self.folder/"model.safetensors").read_bytes())
        self.assertEqual(set(FAMILIES),{s["architecture"] for s in q.sources() if s["folder"]!="models"})
        self.assertEqual(len(FAMILIES),45)

    def job(self,profile,mode="fast"):
        with quant_resume.session(["--quality",mode,"models",profile,"Fixture"]):
            return q.run("models",profile,"Fixture",quality_mode=mode)

    def test_profile_roundtrip(self):
        for profile in q.PROFILES:
            with self.subTest(profile=profile):
                result = self.job(profile)
                path,meta = q.resolve_model(result["id"])
                self.assertEqual(meta["profile"],profile)
                self.assertEqual(meta["container"],"heretic")
                self.assertTrue(layout.verify(path,meta["tensors"]))
                target = self.root/f"restored-{profile}"
                restore(path,target)
                files=list(target.glob("*.safetensors"))
                back={k:v for file in files for k,v in load_file(file).items()}
                self.assertEqual(set(back),set(self.weights))
                for key,w in self.weights.items():
                    self.assertEqual(tuple(back[key].shape),tuple(w.shape))
                    self.assertEqual(back[key].dtype,w.dtype)
                    self.assertTrue(torch.isfinite(back[key]).all())
                self.assertTrue(torch.equal(back["narrow.weight"],self.weights["narrow.weight"]))
                self.assertLess(float((back["model.layers.1.experts.weight"].float()-self.weights[
                    "model.layers.1.experts.weight"]).square().mean()),.6)
                self.assertIsNone(meta["quality"])

    def test_nvfp4_activation_modes_in_gguf_and_catalog(self):
        payloads = []
        for mode in ("W4A4", "W4A8", "W4A16"):
            args = ["--quality", "fast", "--nvfp4-mode", mode,
                    "models", "NVFP4", "Fixture-NVFP4-" + mode]
            with quant_resume.session(args):
                q._dispatch(args)
            item, path, meta = next(row for row in q.models() if row[0]["nvfp4_mode"] == mode)
            self.assertEqual(meta["nvfp4_mode"], mode)
            self.assertIn(mode, item["name"])
            reader = layout.converter()[0].GGUFReader(str(path))
            self.assertEqual(reader.fields["heretic.nvfp4_mode"].contents(), mode)
            packed = {t.name: t.data.tobytes() for t in reader.tensors if t.tensor_type.name == "NVFP4"}
            self.assertTrue(packed)
            flags = reader.fields.get("general.tensor_extra.prec_a4")
            self.assertEqual(flags.contents() if flags else None,
                             None if mode == "W4A4" else [False] * len(packed))
            payloads.append(packed)
            del reader, flags
        self.assertEqual(payloads[0], payloads[1])
        self.assertEqual(payloads[0], payloads[2])

    def test_low_space_uses_selected_folder_for_both_temp_and_final(self):
        from heretic import disk_guard, quant_storage
        target = self.root/"다른 폴더"
        with (patch.object(quant_storage, "_space", side_effect=[1, 12*2**30]),
              disk_guard.watch(self.fail, lambda data: disk_guard.reply(str(target)))):
            result = self.job("Q8_0")
        path, receipt = q.resolve_model(result["id"])
        self.assertEqual(path, target/"Fixture-Fast.gguf")
        self.assertEqual(receipt["id"], result["id"])
        self.assertTrue(layout.verify(path, receipt["tensors"]))
        self.assertFalse((q.QUANTIZATION/"Q8"/path.name).exists())
        self.assertEqual(quant_resume.pending(), [])

    def test_measurement_covers_every_dynamic_format(self):
        from types import SimpleNamespace
        for name in ("token_embd.weight","output.weight","blk.0.attn_k.weight",
                     "blk.3.ffn_down_exps.weight","model.embed_tokens.weight"):
            for cols in (128,256,512):
                t = SimpleNamespace(shape=(256,cols),dtype=SimpleNamespace(name="BF16"))
                measured=set(layout.choices(name,t,"GSQ"))
                for profile in q.RCO:
                    options=set(layout.choices(name,t,profile))
                    if len(options)>1:
                        self.assertFalse(options-measured,(name,cols,profile))

    def test_resume_partial(self):
        from heretic import quant_portable
        original=quant_portable._write
        call=[0]
        def interrupt(*args):
            call[0]+=1
            if call[0]==3:
                raise KeyboardInterrupt
            return original(*args)
        with patch.object(quant_portable,"_write",side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.job("Q8_0")
        key=next(quant_resume.HOME.iterdir()).name
        with quant_resume.session(["--resume",key]):
            result=q.run("models","Q8_0","Fixture")
        path,meta=q.resolve_model(result["id"])
        self.assertTrue(layout.verify(path,meta["tensors"]))

    def test_resumes_the_accepted_slot_during_publication(self):
        from heretic.quant_portable import _verify_refinement
        from types import SimpleNamespace
        original=self.job("IQ2_S")
        good,meta=q.resolve_model(original["id"])
        tmp=self.root/"publish.part"
        tmp.write_bytes(b"GG")
        job=SimpleNamespace(state={"portable_stages":{"slot":"a.part"}},path=lambda _:good)
        _verify_refinement(job,tmp,meta["tensors"])
        job.state={"row_output_ready":True}
        _verify_refinement(job,tmp,meta["tensors"])
        job.state={"portable_stages":{"slot":"bad"}}
        with self.assertRaises(ValueError):
            _verify_refinement(job,tmp,meta["tensors"])

    def test_tokenizer_compat_invalidates_measurements(self):
        from heretic.quant_portable_serving import source_fingerprint
        before=source_fingerprint(self.folder)
        tok=self.folder/"tokenizer-compat"
        tok.mkdir()
        (tok/"tokenizer.json").write_text("{}")
        self.assertNotEqual(before,source_fingerprint(self.folder))

    def test_portable_replacement_uses_matched_heldout_output(self):
        from heretic.quant_selection import portable_improved, replacement_allowed
        def split(tag,kl):
            m=dict(kl_divergence=kl,positions=100,top1_matches=80,top1_agreement_pct=80.,
                   vocabulary=248320,kl_direction="source || gguf",unit="nats")
            return dict(input_set=tag,token_ids_sha256=tag,sequences=4,metrics=m.copy(),
                        long_context_8192_plus=m.copy())
        def score(kl):
            return dict(**split("report",kl),selection=split("selection",kl),schema=2,
                        evaluation="text",source_files=["a"],source_dtype="BF16",device="cuda")
        old,new=score(.2),score(.1)
        gate=dict(previous=old,candidate=new,accepted=True,meets_quality_gate=True)
        result=dict(pipeline=layout.RECIPE,quality=new,repair=dict(previous_id="x",comparison=gate))
        self.assertTrue(replacement_allowed(result,"x"))
        self.assertFalse(portable_improved(new,old))
        self.assertFalse(replacement_allowed(result,"y"))
        new["long_context_8192_plus"]["kl_divergence"]=.3
        self.assertFalse(replacement_allowed(result,"x"))
        self.assertFalse(portable_improved(None,new))

    def test_modes_with_no_model_graph_keep_previous_exports(self):
        original=self.job("IQ2_S")
        parent,_=q.resolve_model(original["id"])
        checksum=parent.read_bytes()
        for mode in ("balanced","high","high_plus",*q.REFINE_MODES):
            with self.subTest(mode=mode):
                options={}
                if mode=="high_plus":
                    options["gsq_percent"]=1
                if mode in q.REFINE_MODES:
                    options.update(prior=original,save_mode="separate")
                with quant_resume.session(["--quality",mode,"models","IQ2_S","Fixture"]):
                    result=q.run("models","IQ2_S","Fixture",quality_mode=mode,**options)
                path,meta=q.resolve_model(result["id"])
                self.assertNotEqual(path,parent)
                self.assertEqual(checksum,parent.read_bytes())
                self.assertEqual(meta["quality_mode"],mode)
                self.assertEqual(meta["optimization"]["objective"],"weights")
                from heretic.quant_post import PRESETS
                from heretic.quant_refine_mix import MODES
                self.assertEqual(meta["optimization"]["stages"][0]["scale_steps"],
                                 MODES[PRESETS.get(mode,mode)])
                self.assertIsNone(meta["quality"])
                layout.verify(path,meta["tensors"])


if __name__=="__main__":
    unittest.main()
