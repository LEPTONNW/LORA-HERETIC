# SPDX-License-Identifier: AGPL-3.0-or-later
"""Qwen4 overlay smoke test with tiny synthetic experts and token IDs only."""
from contextlib import ExitStack, nullcontext
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch


@skipUnless(find_spec("transformers.models.qwen4_moe"), "Qwen4 BF16 dependency overlay required")
class Qwen4GraphTests(TestCase):
    def test_teacher_student_vjp_and_search(self):
        self._exercise(torch.device("cpu"))

    @skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Requires BF16 CUDA")
    def test_cuda_teacher_student_vjp_and_search(self):
        self._exercise(torch.device("cuda:0"))

    def _exercise(self, device):
        from safetensors.torch import save_file
        from transformers import AutoModelForImageTextToText, Qwen4MoeConfig
        from heretic import qwen4_pack as pack
        from heretic.layer_stream import Checkpoint
        from heretic.quant_portable_capture import StreamingModel, _CpuConv
        from heretic.qwen4_refine_graph import Graph
        from heretic.qwen4_refine_weights import Experts, Shape

        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(torch.random.fork_rng(devices=[0] if device.type=="cuda" else []))
        torch.manual_seed(67)
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        cfg = Qwen4MoeConfig(
            text_config=dict(
                hidden_size=64, num_hidden_layers=4, layer_types=["linear_attention"]*3+["full_attention"],
                vocab_size=320, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128,
                shared_expert_intermediate_size=48, hc_count=4, hc_lowrank=16,
                linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=32, indexer_compress_ratio=4,
                ngram_vocab_size_base=128, ple_embed_dim=64, ple_layer_ids=[2], heads_per_ngram=2,
                ngram_size=3, split_ngram_parts=4, make_ngram_vocab_size_divisible_by=32,
                pad_token_id=0, eos_token_id=1, bos_token_id=2, max_position_embeddings=16384,
                rope_parameters=dict(rope_theta=10000, rope_type="default", mrope_section=[1,1,2],
                                     partial_rotary_factor=.25, mrope_interleaved=True)),
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, out_hidden_size=64,
                               num_heads=4, num_position_embeddings=16, deepstack_visual_indexes=[]),
            tie_word_embeddings=False)
        teacher = AutoModelForImageTextToText.from_config(
            cfg, dtype=torch.bfloat16, experts_implementation="eager").requires_grad_(False).eval()
        source = root/"bf16"
        teacher.config.save_pretrained(source)
        state = dict(teacher.state_dict())
        for i, w in enumerate(state.pop(pack.PLE+".weight").chunk(4)):
            state[f"{pack.PLE}.shard_{i}.weight"] = w.clone()
        save_file(state, source/"model.safetensors")
        store = Checkpoint(source)
        text = teacher.config.text_config.to_dict()
        shape = Shape.from_config(text)
        groups = pack.plan(store.entries, text)
        cpu = torch.device("cpu")
        ple_scale = pack.table_scale(groups[0], cpu, None)
        out = root/"w4a16"
        out.mkdir()
        index = {}
        for j, group in enumerate(groups):
            layout,_ = pack.header(group)
            path = out/f"test-{j}.safetensors"
            pack.write_shard(path,group,layout,cpu,[(1.,1.)]*shape.layers,ple_scale,lambda:None)
            index.update(dict.fromkeys(layout,path.name))
        (out/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
        job = SimpleNamespace(folder=out, path=lambda name:out/name)
        pages = Experts(out,shape,job)
        ids = torch.randint(2,300,(3,16))
        gains = torch.linspace(.98,1.02,shape.layers*3*shape.experts).reshape(shape.layers,3,shape.experts)
        gains = gains.to(device)
        conv = _CpuConv() if device.type == "cpu" else nullcontext()
        with StreamingModel(source,store,device) as rt, conv:
            graph = Graph(rt,pages,job,ple_scale)
            loss,gradient = graph.gradient(ids,None,gains,ids.numel())
            self.assertTrue(loss>0)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()),0.)
            graph.rank_weight = .05
            ranked, ranked_grad = graph.gradient(ids,None,gains,ids.numel())
            self.assertEqual(ranked,loss)
            self.assertTrue(torch.isfinite(ranked_grad).all())
            graph.rank_weight = 0.
            if device.type=="cuda":
                with (graph.accelerate(),
                      patch("heretic.qwen4_refine_staging.device_room",return_value=16<<30),
                      patch("heretic.qwen4_refine_staging.host_room",return_value=1<<30)):
                    for _ in range(2):
                        staged,grad = graph.gradient(ids,None,gains,ids.numel())
                        self.assertEqual(loss,staged)
                        torch.testing.assert_close(gradient,grad,rtol=0,atol=0)
                        self.assertTrue(graph.pipeline.prefetch)
                        self.assertIsNone(graph.pipeline.pending)
                        self.assertTrue(graph.pipeline.fixed)
                        self.assertFalse(any(".mlp.experts." in k for k in graph.pipeline.fixed))
                    with patch("heretic.qwen4_refine_staging.device_room",return_value=0):
                        staged,grad = graph.gradient(ids,None,gains,ids.numel())
                        self.assertEqual(loss,staged)
                        torch.testing.assert_close(gradient,grad,rtol=0,atol=0)
                        self.assertFalse(graph.pipeline.prefetch)
                        self.assertFalse(graph.pipeline.fixed)
                self.assertIsNone(graph.pipeline)
                self.assertIsNone(rt.transform)
                # Cross the sparse-attention budget with a real unbroken 16K pass.
                with graph.accelerate():
                    graph.rank_weight = .05
                    sequence = torch.randint(2,300,(1,16384))
                    loss16,gradient16 = graph.gradient(sequence,None,gains,sequence.numel())
                    self.assertTrue(loss16>0 and torch.isfinite(gradient16).all())
                    graph.rank_weight = 0.
            # Keep all student layers in a single graph. Compare both the value
            # and expert adjoints with layerwise recomputation and streamed KL.
            target = []
            inputs = graph.inputs([(x,torch.ones_like(x)) for x in ids.split(2)])
            with torch.no_grad():
                for batch,_,_ in inputs:
                    t = rt.project(rt.forward(batch)).float().log_softmax(-1)
                    target.append(t)
                hidden = graph.start(inputs)
            for x in hidden:
                x.requires_grad_(True)
            params = gains.clone().requires_grad_()
            with ExitStack() as stack:
                for i in range(shape.layers):
                    layer = stack.enter_context(graph.layer(i,gains=params[i],backward=True))
                    graph.advance(layer,hidden,inputs)
                stack.enter_context(rt._page(None))
                objective = 0.
                for p, x in zip(target,hidden,strict=True):
                    q = rt.project(rt.model.hyper_connection_mixer(x.to(device))).float().log_softmax(-1)
                    objective = objective + (p.exp()*(p-q)).sum()/ids.numel()
                true_grad, = torch.autograd.grad(objective,params)
            self.assertAlmostEqual(loss,float(objective.detach()),places=6)
            torch.testing.assert_close(gradient,true_grad,rtol=1e-5,atol=1e-8)
            self.assertIsNone(rt.transform)
            self.assertIsNone(rt.lookup_transform)
            records = []
            hidden = graph.start(inputs)
            for i in range(shape.layers):
                records.append(graph.hessian_layer(i,hidden,inputs,slot=None,target="a",gains=gains))
            pages.verify("a",records)
            self.assertGreater(sum(r["codes"] for r in records),0)
            # The unquantized model's gate/up and down matrices have different
            # row counts. Exercise partial, non-zero-start HF export as well.
            read = pages.export("a",gains.cpu())
            for index, name in enumerate(("gate","up","down")):
                packed, scales, global_ = read(1,name,1,3)
                w,s,g = shape.views(pages.page(1,"a"),index)
                self.assertTrue(torch.equal(packed,w[1:3]))
                self.assertTrue(torch.equal(scales.float(),s[1:3].float()))
                self.assertTrue(torch.equal(global_,g[1:3]*gains.cpu()[1,index,1:3]))
            candidate, grad = graph.gradient(ids,"a",gains,ids.numel())
            self.assertTrue(candidate>0)
            self.assertTrue(torch.isfinite(grad).all())
            self._evaluate(graph,source,gains,job)

    def _evaluate(self, graph, source, gains, job):
        from heretic import qwen4_refine_eval as scoring
        from heretic import quant_bench_data as data

        job.state = {}
        quotas = {label:8+i for i,label in enumerate(data.QUOTAS)}
        quotas["long"] = 8195
        sets = {}
        for split in data.SPLITS:
            sets[split] = [dict(label=k,ids=torch.randint(2,300,(v,)).tolist()) for k,v in quotas.items()]
            next(r for r in sets[split] if r["label"]=="tools")["call"] = [1,4]
        hashes = dict(SELECTION="A", REPORT="B")
        extra = []
        for ids in torch.randint(2,300,(100,12)).split(8):
            ids[0,:3] = 0
            extra.append((ids,ids.ne(0)))
        forward = graph.forward
        def checked(*args):
            self.assertFalse(torch.is_grad_enabled())
            return forward(*args)

        with (patch.object(scoring.bench,"_prepare",return_value=(sets,hashes)),
              patch.object(scoring,"alpaca_batches",return_value=(extra,"synthetic")),
              patch.object(scoring,"host_room",return_value=0),
              patch.object(data,"QUOTAS",quotas),
              patch.object(data,"BUDGET",sum(quotas.values())),
              patch.object(data,"LIMIT",max(quotas.values())),
              patch.object(graph,"forward",side_effect=checked)):
            result = scoring.evaluate(graph,source,"test",job,"a",gains,"mock")
            graph.controls = (None,sets["SELECTION"])
            probe = scoring.step_check(graph,"a",gains,"tiny")
            self.assertEqual(probe["long_context_8192_plus"]["positions"],3)
            self.assertEqual(probe["metrics"]["positions"],sum(quotas.values())-len(quotas))
        for split, record in (("SELECTION",result["selection"]),("REPORT",result)):
            self.assertEqual(record["token_ids_sha256"],hashes[split])
            self.assertEqual(record["metrics"]["positions"],sum(quotas.values())-len(quotas))
            self.assertEqual(record["tool_call_body"]["positions"],2)
            self.assertEqual(record["long_context_8192_plus"]["positions"],3)
            self.assertEqual(set(record["by_group"]),set(quotas))
        self.assertEqual(result["harmless_alpaca"]["token_ids_masks_sha256"],"synthetic")
        self.assertEqual(result["harmless_alpaca"]["positions"],100)
        self.assertEqual(len(result["layers"]),graph.shape.layers)
        json.dumps(result,allow_nan=False)
