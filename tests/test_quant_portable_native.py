# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native converter round trips. All model weights and inputs are synthetic."""
import copy
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from heretic import quant_portable as portable
from heretic import quant_portable_encode as codec
from heretic import quant_portable_gguf as layout
from heretic import quant_portable_graph as graph
from heretic.layer_stream import Checkpoint
from heretic.quant_portable_capture import StreamingModel, _Collector


class Job:
    def __init__(self, folder):
        self.folder = folder
        self.state = {}

    def path(self, key):
        return self.folder / key

    def save(self, stage, **state):
        self.state.update(state)


def toy(family="Qwen2", *, split=False):
    import transformers

    args = dict(hidden_size=256, num_attention_heads=8, num_key_value_heads=2,
                intermediate_size=256, num_hidden_layers=2, vocab_size=64, head_dim=32,
                max_position_embeddings=128, use_cache=False,
                pad_token_id=0, bos_token_id=1, eos_token_id=2)
    if family.startswith("Deepseek"):
        # Cover an unaligned K slice held at BF16 and both halves quantized.
        args.pop("head_dim")
        args.update(first_k_dense_replace=1, kv_lora_rank=64, q_lora_rank=64, n_group=1,
                    n_routed_experts=4, n_shared_experts=1, qk_nope_head_dim=32 if split else 16,
                    qk_rope_head_dim=16, topk_group=1, v_head_dim=32, num_experts_per_tok=2,
                    num_key_value_heads=8, moe_intermediate_size=256)
    cfg = getattr(transformers,family+"Config")(**args)
    text = getattr(transformers,family+"Model")._from_config(cfg,dtype=torch.bfloat16).eval()
    state = {"model." + k: v for k, v in text.state_dict().items()}
    if split:
        for key in list(state):
            if ".experts." not in key:
                continue
            prefix = key.rsplit(".",1)[0]
            parts = ("gate_proj", "up_proj") if key.endswith("gate_up_proj") else ("down_proj",)
            for i, expert in enumerate(state.pop(key)):
                for name,part in zip(parts, expert.chunk(len(parts)), strict=True):
                    state[f"{prefix}.{i}.{name}.weight"] = part.clone()
    return text, dict(cfg.to_dict(), architectures=[family+"ForCausalLM"]), state


def qwen4():
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

    cfg = Qwen4MoeTextConfig(
        vocab_size=64, hidden_size=256, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=1, head_dim=16, hc_count=2, hc_lowrank=16,
        ple_layer_ids=[1], ple_embed_dim=512, ngram_size=3, heads_per_ngram=2,
        ngram_vocab_size_base=37, split_ngram_parts=2, num_experts=4,
        num_experts_per_tok=2, moe_intermediate_size=256, shared_expert_intermediate_size=256,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=4, indexer_head_dim=16, eos_token_id=3,
        layer_types=["linear_attention", "indexed_attention"],
        rope_parameters={"rope_type":"default", "rope_theta":10000., "mrope_section":[4,2,2]})
    text = Qwen4MoeTextModel._from_config(
        cfg, dtype=torch.bfloat16, experts_implementation="eager").eval()
    config = dict(architectures=["Qwen4MoeForConditionalGeneration"],
                  model_type="qwen4_moe", text_config=cfg.to_dict())
    state = {"model.language_model." + k: v for k, v in text.state_dict().items()}
    key = next(k for k in state if k.endswith("ngram_embedding.weight"))
    table = state.pop(key)
    for i, part in enumerate(table.chunk(2)):
        state[key.replace("embedding.weight",f"embedding.shard_{i}.weight")] = part.contiguous().clone()
    return text, config, state


class NativeTests(TestCase):
    def _gradients(self, runtime, weights, ids, inventory):
        from heretic.quant_portable_train import _gradient_batch

        # Use both row-wise gains and a per-matrix factor. Real logits and
        # the same decoded GGUF are used in both autograd paths.
        forward = runtime.forward
        def direct(tokens, **kwargs):
            kwargs["checkpoint"] = False
            return forward(tokens, **kwargs)

        def measure():
            weights.gains = {
                k: torch.linspace(.98,1.02,math.prod(inventory[k].shape[:-1])
                                  if k.startswith("blk.0.") else 1).requires_grad_()
                for k,kind in weights.plan.items() if k.startswith("blk.") and kind == "Q8_0"}
            loss = _gradient_batch(runtime, weights, ids, ids.numel())
            grads = {k: p.grad.clone() for k,p in weights.gains.items() if p.grad is not None}
            self.assertGreater(loss, 0)
            for layer in range(2):
                self.assertTrue(any(k.startswith(f"blk.{layer}.") and grad.abs().sum() > 0
                                    for k,grad in grads.items()))
            self.assertTrue(all(torch.isfinite(g).all() for g in grads.values()))
            self.assertTrue(all(p.is_meta for p in runtime.model.parameters()))
            return loss, grads
        with torch.enable_grad():
            recomputed = measure()
            with patch.object(runtime, "forward", direct):
                eager = measure()
            torch.testing.assert_close(recomputed, eager, atol=0., rtol=0.)
        weights.gains = {}

    def _check(self, folder, build):
        model, cfg, state = build()
        state["lm_head.weight"] = torch.randn(64, 256).bfloat16()
        (folder/"config.json").write_text(json.dumps(cfg), encoding="utf-8")
        save_file(state, folder/"model.safetensors")
        store = Checkpoint(folder)
        job = Job(folder/"work")
        job.folder.mkdir()
        gguf = layout.converter()[0]
        with torch.no_grad():
            converter = layout.prepare(folder, store, cfg, folder/"toy.gguf", "toy")
            self.assertNotEqual(converter.gguf_writer.arch, "heretic")
            inventory = {k:copy.copy(t) for k,t in converter.gguf_writer.tensors[0].items()}
            names = layout.origins(converter, store)
            plan = {k:layout.choices(k, t, "Q8_0")[0] for k,t in inventory.items()}
            links = graph.routes(converter, store, names, inventory, plan)
            self.assertIn("lm_head.weight", links)
            codec.setup(folder, store, job.folder)
            ids = torch.randint(0, 64, (2,16))
            with StreamingModel(folder, store, "cpu") as runtime:
                inputs = _Collector()
                teacher = runtime.forward(ids, inputs)
                ref = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            use_cache=False).last_hidden_state
                torch.testing.assert_close(teacher, ref)
                inputs.dev = True
                runtime.forward(ids.flip(-1), inputs)
                probes = inputs.write(job.folder, "fixture")
                paths = {k: job.path(v[0]) for k,v in probes.items()}
                if store.qwen4:
                    src = "model.language_model.layers.0."
                    fused = src + "mlp.experts.gate_up_proj"
                    self.assertIn(fused, paths)
                    self.assertEqual(len(links[fused]), 2)
                    out, = links[src + "linear_attn.out_proj.weight"]
                    h = torch.arange(32)
                    reordered = h.reshape(2,2,8).transpose(0,1).contiguous().flatten()
                    adjusted, = graph.align_moments(converter, out[0], (h,))
                    torch.testing.assert_close(adjusted, reordered)
                    self.assertEqual(plan["per_layer_token_embd.weight"], "Q8_0")
                # The toy IDs have no pretrained BPE. All architecture metadata
                # and tensor mapping still run through the bundled converter.
                converter.set_vocab = lambda: converter.gguf_writer.add_tokenizer_model("none")
                expected = portable._encode(converter, gguf, inventory, plan, names, paths,
                                            "Q8_0", "fast", job, job.folder)
                file = job.path("publish.part")
                self.assertTrue(layout.verify(file,expected))
                weights = graph.Weights(gguf, file, links, plan)
                runtime.transform = weights
                runtime.lookup_transform = weights.lookup
                for name in links:
                    w = state[name]
                    decoded = weights(name, w)
                    nmse = (decoded.float()-w.float()).square().mean() / w.float().square().mean().clamp_min(1e-12)
                    self.assertLess(float(nmse), .001, name)
                got = runtime.forward(ids)
                self.assertTrue(torch.isfinite(got).all())
                self.assertEqual(runtime.project(got).shape, (2,16,64))
                if store.qwen4 or cfg["model_type"].startswith("deepseek"):
                    self._gradients(runtime, weights, ids, inventory)
                runtime.transform = runtime.lookup_transform = None
                del weights
        gc.collect()

    def _toy(self, build):
        threads = torch.get_num_threads()
        try:
            with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]), patch.dict(os.environ):
                torch.manual_seed(32)
                self._check(Path(tmp).resolve(), build)
        finally:
            torch.set_num_threads(threads)

    def test_model_type_only_uses_registered_converter(self):
        _, cfg, state = toy("Qwen2")
        cfg.pop("architectures")
        with TemporaryDirectory() as base:
            folder=Path(base).resolve()
            (folder/"config.json").write_text(json.dumps(cfg),encoding="utf8")
            save_file(state,folder/"model.safetensors")
            store=Checkpoint(folder)
            result=layout.prepare(folder,store,cfg,folder/"toy.gguf","toy")
            self.assertEqual(result.gguf_writer.arch,"qwen2")
            cfg["architectures"]=["DifferentCustomModel"]
            (folder/"config.json").write_text(json.dumps(cfg),encoding="utf8")
            cfg=json.loads((folder/"config.json").read_bytes())
            result=layout.prepare(folder,Checkpoint(folder),cfg,folder/"custom.gguf","custom")
            self.assertEqual(result.gguf_writer.arch,"heretic")

    def test_qwen2_native(self):
        self._toy(toy)

    def test_native_text_families(self):
        for family in ("Glm4", "Mistral", "Granite", "Olmo", "Phi", "Llama"):
            with self.subTest(family=family):
                self._toy(lambda: toy(family))

    def test_mla_fused_and_split_experts(self):
        for family in ("DeepseekV2","DeepseekV3"):
            for split in (True,False):
                with self.subTest(family=family, split=split):
                    self._toy(lambda: toy(family, split=split))

    @skipUnless(importlib.util.find_spec("transformers.models.qwen4_moe"), "Qwen4 overlay required")
    def test_qwen4_native(self):
        self._toy(qwen4)

    @skipUnless(importlib.util.find_spec("transformers.models.qwen4_moe"), "Qwen4 overlay required")
    def test_qwen4_all_standard_profiles_from_same_calibration(self):
        from heretic import quantization as q
        with TemporaryDirectory() as tmp, patch.dict(os.environ), torch.random.fork_rng(devices=[]), \
                patch("torch.cuda.is_available",return_value=False):
            folder=Path(tmp).resolve()
            torch.manual_seed(12)
            _, cfg, state=qwen4()
            state["lm_head.weight"]=torch.randn(64,256).bfloat16()
            (folder/"config.json").write_text(json.dumps(cfg),encoding="utf8")
            save_file(state,folder/"model.safetensors")
            store=Checkpoint(folder)
            gguf=layout.converter()[0]
            codec.setup(folder,store,folder)
            ids=torch.randint(0,64,(2,16))
            with torch.no_grad(), StreamingModel(folder,store,"cpu") as runtime:
                inputs=_Collector()
                runtime.forward(ids,inputs)
                inputs.dev=True
                runtime.forward(ids.flip(-1),inputs)
                paths={k:folder/v[0] for k,v in inputs.write(folder,"fixture").items()}
                rows=None
                for profile in q.PROFILES:
                    if profile=="NVFP4":
                        continue  # The separate Qwen4 dual export has its own tests.
                    with self.subTest(profile=profile):
                        job=Job(folder/profile)
                        job.folder.mkdir()
                        job.key=profile
                        model=layout.prepare(folder,store,cfg,job.path("header.bin"),"toy")
                        inventory={k:copy.copy(t) for k,t in model.gguf_writer.tensors[0].items()}
                        names=layout.origins(model,store)
                        if rows is None:
                            rows=codec.measure(gguf,inventory,names,paths,folder,"fast",job,
                                               fresh=True,repairing=False,model=model)
                        plan,_=codec.plan(gguf,inventory,rows,profile,q.TARGETS.get(profile),"fast")
                        links=graph.routes(model,store,names,inventory,plan)
                        model.set_vocab=lambda: model.gguf_writer.add_tokenizer_model("none")
                        expected=portable._encode(model,gguf,inventory,plan,names,paths,profile,"fast",job,folder)
                        file=job.path("publish.part")
                        self.assertTrue(layout.verify(file,expected))
                        packed=graph.Weights(gguf,file,links,plan)
                        runtime.transform=packed
                        runtime.lookup_transform=packed.lookup
                        logits=runtime.project(runtime.forward(ids))
                        self.assertEqual(logits.shape,(2,16,64))
                        self.assertTrue(torch.isfinite(logits).all())
                        runtime.transform=runtime.lookup_transform=None
                        del packed
            gc.collect()
