# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU-only checks. No model checkpoints, GPU, remote data or chat logs."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from heretic import quant_bench as bench, quant_bench_data as data
from heretic import quant_guard, quant_report, quant_resume


class BenchTests(TestCase):
    def test_same_logits_give_same_kl_for_optimizer_and_benchmark(self):
        from heretic import quant_kl
        torch.manual_seed(36)
        hidden = torch.randn(2, 11, 7)
        heads = torch.randn(2, 67, 7)
        def pair(key, layer, *, rows):
            start, count = rows
            return heads[:, start:start+count]
        reader = SimpleNamespace(pair=pair, store=SimpleNamespace(entries={"h":SimpleNamespace(shape=(67, 7))}))
        ids = torch.tensor([1, 4, 7, 10])
        for cap in (None, 3.):
            ref = quant_kl._distribution(hidden[0, ids], heads[0], cap, chunk=13)
            loss, _ = quant_kl.kl_adjoint(hidden[1, ids], heads[1], cap, ref, chunk=13)
            values, _, _, _ = bench._head(reader, hidden, "h", cap, torch.device("cpu"), vt=7, pt=3)
            self.assertAlmostEqual(loss, float(values[ids].mean()), places=5)

    def test_resumed_candidates_require_both_splits_and_weighted_totals(self):
        def metrics(n, hits, kl):
            return dict(positions=n, top1_matches=hits, top1_agreement_pct=100*hits/n,
                        kl_divergence=kl, kl_p95=kl, kl_max=2., vocabulary=262144,
                        kl_direction="source || gguf", unit="nats")
        sets = {k:[dict(label="ko"),dict(label="code")] for k in data.SPLITS}
        row = dict(token_ids_sha256="a", report_token_ids_sha256="b",
                   metrics=metrics(4,2,.5), report_metrics=metrics(4,3,1.5),
                   by_group={"ko":metrics(1,1,2.), "code":metrics(3,1,0.)},
                   report_by_group={"ko":metrics(1,0,0.), "code":metrics(3,3,2.)})
        state = dict(records=[row])
        job = SimpleNamespace(state=state, benchmark=(sets, dict(SELECTION="a", REPORT="b")))
        with patch.object(data, "BUDGET", 6), patch.object(data, "QUOTAS", {"ko":2,"code":4}):
            row.update(rank=quant_guard.score_vector((.5, .5, .5, .2)), mean_hidden_nmse=.2)
            bench._validate_resume(job)
            for override in (dict(token_ids_sha256="b"), dict(report_token_ids_sha256="a"),
                             dict(rank=quant_guard.score_vector((1.5, 1.5, .25, .2))),
                             dict(metrics=metrics(1,1,.5)), dict(report_metrics=metrics(4,3,1.)),
                             dict(report_metrics=metrics(4,2,1.5))):
                with self.subTest(override=override), self.assertRaises(ValueError):
                    state["records"] = [{**row, **override}]
                    bench._validate_resume(job)

    def test_tool_call_respects_required_and_optional_arguments(self):
        fn = dict(name="add", parameters=dict(required=["x"], properties={"x":{}, "y":{}}))
        row = dict(id="test", function=[fn], question=[[dict(role="user",content="test")]])
        answers = {"test":[{"add":{"x":["",0], "y":["",2]}}]}
        chat, tools = data._chat("tools",row,answers)
        self.assertEqual(chat[-1]["tool_calls"][0]["function"]["arguments"], {"x":0})
        self.assertEqual(tools[0]["function"]["name"], "add")
        answers["test"][0]["add"]["x"] = [""]
        with self.assertRaises(ValueError):
            data._chat("tools",row,answers)

    def test_exact_subset_and_masks(self):
        rows = [dict(ids=list(range(n))) for n in [7, 8, 4, 9]]
        self.assertEqual([len(r["ids"]) for r in data._subset(rows, 12)], [8,4])
        with self.assertRaises(ValueError):
            data._subset(rows, 6)
        layout = bench.Layout(dict(SELECTION=[dict(ids=[2, 4, 6, 8], label="ko")],
                                   REPORT=[dict(ids=[2, 10, 12, 13, 14, 15], label="tools", call=[1,4])]))
        self.assertEqual(layout.ids.tolist(), [2,4,6,2,10,12,13,14])
        self.assertEqual(layout.first.nonzero().flatten().tolist(), [0,3])
        self.assertEqual(layout.report.sum().item(), 5)
        self.assertEqual(layout.calls.nonzero().flatten().tolist(), [4,5])
        self.assertEqual(list(layout.batches(4)), [[(0,3)],[(3,5)]])

    def test_disjoint_sources_and_fingerprints(self):
        sets = dict(SELECTION=[dict(ids=[2,3,1], group="source", label="ko")],
                    REPORT=[dict(ids=[2,4,1], group="other", label="ko")])
        with (patch.object(data, "BUDGET", 3), patch.object(data, "LIMIT", 3),
              patch.object(data, "QUOTAS", {"ko":3}), TemporaryDirectory() as tmp):
            folder = Path(tmp).resolve()
            with patch.object(data, "_build", return_value=sets) as build:
                self.assertEqual(data.prepare(folder,"stub",folder),data.prepare(folder,"stub",folder))
                build.assert_called_once()
            sets["REPORT"][0]["group"] = "source"
            with self.assertRaises(ValueError):
                data.validate(sets)
        job = SimpleNamespace(state={"benchmark_recipe":data.VERSION, "identity":{"tokenizer":"x"},
                                     "benchmark_hashes":{"SELECTION":"changed"}})
        with patch.object(data,"prepare",return_value=(sets,{"SELECTION":"now"})),self.assertRaises(ValueError):
            bench.bind(job,Path("."))

    def test_scores_separate_splits_tool_arguments_and_late_tokens(self):
        import numpy as np
        sets = {s: [dict(ids=[2, 9, 4, 7, 8, 1], label="tools", call=[1, 4]),
                    dict(ids=[2]*8194, label="long")] for s in data.SPLITS}
        with patch.object(data, "QUOTAS", {"long":8194, "tools":6}):
            layout = bench.Layout(sets)
            w = SimpleNamespace(store=SimpleNamespace(entries={}), report=lambda i: {"index":i},
                                sums=np.ones((2,4)))
            vals = (layout.report.double(), ~layout.report, layout.report.float(), 32)
            result = bench._summary(sets, dict(SELECTION="a",REPORT="b"), layout, vals, [(.3,.2)], w, "cpu")
        for item, kl, top in [(result,1.,0.), (result["selection"],0.,100.)]:
            self.assertEqual(item["metrics"]["positions"], 8198)
            self.assertEqual(item["metrics"]["kl_divergence"], kl)
            self.assertEqual(item["metrics"]["top1_agreement_pct"], top)
            self.assertEqual(item["tool_call_body"]["positions"], 2)
            self.assertEqual(item["long_context_8192_plus"]["positions"], 2)
            self.assertEqual(item["by_group"]["tools"]["positions"], 5)
            self.assertEqual(item["first_token"]["positions"], 2)
        self.assertEqual(result["layers"][0]["selection_hidden_state_nmse"], .3)
        self.assertEqual(result["layers"][0]["hidden_state_nmse"], .2)

    def test_tiled_head_matches_full_logits(self):
        torch.manual_seed(93)
        x = torch.randn(2, 41, 7)
        matrices = torch.randn(2, 37, 7)
        matrices[:, 36] = matrices[:, 0]
        def pair(name, layer, rows):
            i, length = rows
            return matrices[:, i:i+length]
        w = SimpleNamespace(store=SimpleNamespace(entries={"head": SimpleNamespace(shape=(37,7))}),pair=pair)
        a,b = (x @ matrices.transpose(-1,-2) / 4).tanh()*4
        kl = (a.double().softmax(-1)*(a.double().log_softmax(-1)-b.double().log_softmax(-1))).sum(-1)
        got, same, margins, vocab = bench._head(w,x,"head",4,torch.device("cpu"),vt=9,pt=8)
        self.assertEqual(vocab,37)
        torch.testing.assert_close(got,kl,rtol=2e-6,atol=1e-6)
        self.assertTrue(torch.equal(same, a.argmax(-1)==b.argmax(-1)))
        torch.testing.assert_close(margins,-a.topk(2).values.diff().flatten(),rtol=1e-5,atol=2e-6)

    @torch.inference_mode()
    def test_tiny_gemma_no_cross_chat_and_correct_kv(self):
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4TextConfig, Gemma4TextDecoderLayer, Gemma4TextRotaryEmbedding)
        torch.manual_seed(9)
        cfg = Gemma4TextConfig(hidden_size=32, head_dim=16, global_head_dim=16, intermediate_size=48,
            num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"], hidden_size_per_layer_input=0,
            attention_k_eq_v=True, sliding_window=5, vocab_size=128)
        cfg._attn_implementation = "sdpa"
        rope = Gemma4TextRotaryEmbedding(cfg)
        pos = torch.arange(23)[None]
        x = torch.randn(2,23,32)
        for i,kind in enumerate(cfg.layer_types):
            window = 5 if not i else None
            blocks = [Gemma4TextDecoderLayer(cfg, i).eval() for _ in range(2)]
            angles = rope(x, pos, kind)
            full = x.clone()
            list(bench._forward(blocks,full,[(0,23)],angles,pos,window,23))
            for size in (1, 4, 11):
                split = x.clone()
                errors = list(bench._forward(blocks,split,[(0,23)],angles,pos,window,size))
                torch.testing.assert_close(full,split,atol=2e-5,rtol=1e-4)
                expected = (full[0]-full[1]).square().sum(1) / full[0].square().sum(1)
                torch.testing.assert_close(torch.cat([e for _,e in errors]), expected, atol=2e-5, rtol=1e-4)
            padded = x.clone()
            list(bench._forward(blocks,padded,[(0,9),(9,14)],angles,pos,window,23))
            solo = x.clone()
            for span in [(0,9),(9,14)]:
                list(bench._forward(blocks,solo,[span],angles,pos,window,23))
            torch.testing.assert_close(padded,solo,atol=2e-5,rtol=1e-4)
            self.assertFalse(torch.allclose(padded[:,9:],full[:,9:]))

    def test_new_jobs_route_all_candidate_tags(self):
        job = SimpleNamespace(state={"benchmark_recipe":data.VERSION})
        with patch.object(quant_resume, "active", job), patch.object(bench,"score",return_value="ok") as mock:
            for tag in ("baseline","previous","fast_q3_k","fast_drift","rco","actual_kl","block_joint","scale_kl",
                        "round-1-scale","round-1-iq-scale"):
                self.assertEqual(quant_report.quality_report(None,label=tag),"ok")
                mock.assert_called_with(None,tag,job)

    def test_old_score_remeasured_only_for_new_protocol(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"stub.gguf"
            path.write_bytes(b"stub")
            old=dict(input_set="quant_examples.aligned-v1.REPORT",sequences=128)
            current=dict(input_set=data.VERSION+".REPORT",token_ids_sha256="new")
            ident=dict(signature="s",tokenizer="t")
            meta=dict(**ident,actual_bpw=2.9,quality=old,sha256=hashlib.sha256(b"stub").hexdigest())
            with (patch.object(quant_guard,"report_gate", return_value={"passed":True}) as gate,
                  patch.object(bench,"score",return_value=current) as rescore):
                checks=quant_guard.compare_files(dict(quality=current, actual_bpw=2.9), ident,
                                  [({"id":"id"},path,meta)],remeasure=rescore)
                rescore.assert_called_once()
                gate.assert_called_once_with(current,current,bounded=False)
                self.assertTrue(checks["checked"][0]["remeasured"])
