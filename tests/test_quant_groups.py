# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic sensitivity, integer budgets and shared gradients. No model files."""
import itertools
import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from heretic import quant_groups as g
from heretic.quant_budget import check_iq2_plan
from heretic.quant_search import Search

if __package__:
    from .test_iq2_profiles import synthetic_allocator, shapes
else:
    from test_iq2_profiles import synthetic_allocator, shapes


def staged(root):
    layers = [{"slot": 0} for _ in range(60)]
    for i in range(30, 48):
        layers[i] = {"slot": -1, "mode": "attn"}
    layers[30]["mode"] = "both"
    layers[49] = {"slot": 1, "mode": "mlp"}
    meta = dict(trial=7, export_kind="merged", plan=dict(stage=4, layers=layers))
    (root / "layerwise-ara.json").write_text(json.dumps(meta))


class GroupTests(TestCase):
    def test_only_modified_projections_are_grouped(self):
        rows = [dict(name=name, layer=layer) for layer, name, _ in shapes()]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, plain = g.partition(rows, root)
            self.assertEqual(plain["counts"], dict(attention=230, mlp=180, embedding=1))
            staged(root)
            labels, meta = g.partition(rows, root)
            self.assertEqual(meta["counts"], dict(attention=212, mlp=178, embedding=1,
                                                 ara_attention=18, ara_mlp=2))
            k = g.PREFIX+"layers.30."
            self.assertEqual(labels[k+"self_attn.q_proj.weight"], "attention")
            self.assertEqual(labels[k+"mlp.gate_proj.weight"], "mlp")
            self.assertEqual(labels[k+"self_attn.o_proj.weight"], "ara_attention")
            self.assertEqual(labels[k+"mlp.down_proj.weight"], "ara_mlp")
            pair = dict(trial=7, repacked=[k+"mlp.down_proj.weight"])
            _, context = g.partition(rows, root, pair)
            self.assertEqual(context["counts"]["ara_mlp"], 1)
            self.assertNotIn("ara_attention", context["counts"])
            pair["repacked"] = [k+"self_attn.q_proj.weight"]
            with self.assertRaises(ValueError):
                g.partition(rows, root, pair)

    def test_integer_dp_matches_exhaustive_search_with_floors(self):
        labels = ["a","b","a","b","fixed"]
        sizes = np.array([[3,6,9],[5,3,8],[6,3,9],[2,5,7],[11,15,20]])
        allowed = np.ones_like(sizes, dtype=bool)
        allowed[0,0] = False
        initial = np.array([2,1,0,1,1])
        dp = g.GroupDP(labels,sizes,seed=initial,allowed=allowed)
        def valid(choice):
            weights = sizes[np.arange(5),list(choice)]
            return (allowed[np.arange(5),list(choice)].all() and
                    weights[0]+weights[2]==15 and weights[1]+weights[3]==8 and weights[4]==15)
        possible = [list(t) for t in itertools.product(range(3),repeat=5) if valid(t)]
        for seed in range(12):
            scores = torch.randn(5,3,generator=torch.Generator().manual_seed(seed))
            result = dp(scores)
            self.assertTrue(valid(result))
            self.assertEqual(float(scores[range(5),result].sum()),
                             min(float(scores[range(5),c].sum()) for c in possible))

    def test_independent_projection_and_transport(self):
        tags = list(g.GROUPS)*2 + ["fixed"]
        sizes = np.array([[2,4]]*4 + [[4,2]]*4 + [[2,4]])*10_000_000
        dp = g.GroupDP(tags, sizes)
        rng = torch.Generator().manual_seed(12)
        x = dp.retract(torch.randn(9,2,dtype=torch.double,generator=rng))
        moments = torch.zeros_like(x), torch.zeros_like(x)
        for step in range(1,5):
            grad = torch.randn(x.shape,dtype=x.dtype,generator=rng)
            x, moments = dp.update(x,grad,moments,step,.15)
            p = x.softmax(1)
            normal = p*(dp.costs-(p*dp.costs).sum(1,keepdim=True))
            for i in range(4):
                ix = [i,i+4]
                self.assertAlmostEqual(float((p[ix]*dp.costs[ix]).sum()),6.,places=8)
                self.assertAlmostEqual(float((moments[0][ix]*normal[ix]).sum()),0.,places=10)
            self.assertEqual(float(p[-1,0]),1.)

    def test_group_targets_respond_to_sensitivity_at_constant_bpw(self):
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            root = Path(tmp)
            rows = json.loads((root/"sensitivity.json").read_text())
            staged(root)
            groups, _ = g.partition(rows, root)
            target = dict(profile="IQ2_S_M",target=2.9)
            search = Search("high",0,rows,target,solve,clock=lambda:0)
            search.config = dict(search.config,iterations=3,feedback=2)
            search.groups = groups
            totals = []
            for rnd in range(2):
                weights = [4. if rnd and groups[r["name"]]=="ara_mlp" else 1. for r in rows]
                out = search.allocate(weights, rnd)
                budgets = out["initial"]["group_budgets"]
                self.assertEqual(set(budgets), {*g.GROUPS,"embedding"})
                totals.append(budgets["ara_mlp"]["bytes"])
                for key in ("initial","best","checkpoint","final","development"):
                    choice = out.get(key)
                    if not choice:
                        continue
                    check_iq2_plan(choice["plan"])
                    self.assertEqual(choice["group_budgets"],budgets)
                    self.assertTrue(0 <= 2.9-choice["payload_bpw"] < .001)
                    self.assertEqual(sum(x["bytes"] for x in budgets.values())+
                                     choice["fixed_f32_bytes"],choice["bytes"])
            self.assertGreater(totals[1], totals[0])

    def test_mixed_profiles_keep_target_and_embedding_for_each_round(self):
        from heretic import quantization as q
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            root = Path(tmp)
            staged(root)
            rows = json.loads((root/"sensitivity.json").read_text())
            gguf = sys.modules["dense31"].gguf
            extra = dict(IQ2_XS=(256,74), IQ3_XXS=(256,98), Q4_K=(256,144), Q6_K=(256,210))
            for key, (width, size) in extra.items():
                gguf.GGML_QUANT_SIZES[key] = (width,size)
                gguf.GGMLQuantizationType[key] = key
                sys.modules["iq31"].types.append(NS(name=key))
                for row in rows:
                    value = 5.0 / size
                    row["types"][key] = dict(nmse=value,validation=value)
                    row["train_batches"].append([value, value*.87])
            groups, _ = g.partition(rows,root)
            config = dict(records=rows, groups=groups, weights=[1.]*411, steps=2,
                          round_no=0, expired=lambda:False)
            for profile in q.RCO:
                with self.subTest(profile=profile):
                    target = q.TARGETS[profile]
                    out = solve(profile,target,search=config)
                    for k in ("best","final","development"):
                        item = out[k]
                        self.assertTrue(0 <= target-item["payload_bpw"] < .001)
                        self.assertEqual(item["group_budgets"],out["initial"]["group_budgets"])
                        self.assertEqual(item["plan"][g.EMBED],out["initial"]["plan"][g.EMBED])

    def test_selection_checkpoints_and_reports_the_winning_budgets(self):
        self._group_search("high")

    def test_balanced_groups_resume_without_kl_backward(self):
        self._group_search("balanced")

    def _group_search(self, mode):
        from heretic import quant_kl, quant_block, quant_resume, quant_selection, quant_search
        from heretic import quant_report, quantization as q
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            root = Path(tmp).resolve()
            staged(root)
            (root / "capture.json").write_text("{}")
            base = solve("IQ2_S", 2.75)
            sizes = sys.modules["dense31"].gguf.GGML_QUANT_SIZES
            projections = {v:k for k,v in g._PROJECTIONS.items()}
            layers = {}
            def write(handle, profile, name, *, plan, **kwargs):
                parts = [[] for _ in range(61)]
                assigned = {}
                for i, k, count in shapes():
                    fmt = plan["plan"][k]
                    width, size = sizes[fmt]
                    label = "token_embd.weight"
                    if k != g.EMBED:
                        projection = k.split(f"layers.{i}.")[1].removesuffix(".weight")
                        label = f"blk.{i}.{projections[projection]}.weight"
                    assigned[label] = fmt
                    parts[i].append(dict(name=label, bytes=count//width*size))
                layers[handle] = [dict(tensors=t, selection_hidden_state_nmse=.001) for t in parts]
                handle.write(b"test")
                handle.flush()
                return dict(plan=assigned,types={},actual_bpw=plan["payload_bpw"],target_bpw=2.75)
            def quality(handle, *, label, reference):
                metrics = dict(kl_divergence=.2,kl_p95=.7,vocabulary=262144,kl_direction="source || gguf",
                               unit="nats",positions=10,top1_matches=8,top1_agreement_pct=80.)
                return dict(metrics=metrics, layers=layers[handle][:60], shared=layers[handle][-1],
                            selection=dict(token_ids_sha256="test",metrics=metrics))
            def kl_pass(handle, search, result, job):
                self.assertEqual(len(search.groups),411)
                self.assertEqual(result["rco_groups"]["budgets"],
                                 job.state["winner"]["rco_groups"]["budgets"])
                return None,{},dict(steps=2, selected=False)
            def run():
                return quant_selection.choose(root/"tmp","IQ2_S","test",root,
                                               quality_mode=mode, group_source=(root,None))
            modes = dict(quant_search.MODES[mode], iterations=2, feedback=1, proposals=3)
            modules = dict(allocate31=NS(solve=solve),export31=NS(write_candidate=write),
                           quality_data31=NS(GSQ_STEPS=32,REFIT_STEPS=48))
            with (patch.dict(sys.modules, modules),patch.dict(quant_search.MODES,{mode:modes}),
                  patch.object(quant_selection, "_publish_bytes"),
                  patch.object(quant_selection.shutil,"disk_usage",return_value=NS(free=2**40)),
                  patch.object(quant_block,"refine_blocks",return_value=dict(layers=[])) as blocks,
                  patch.object(quant_kl,"refine",side_effect=kl_pass) as backward,
                  patch.object(quant_report,"quality_report",side_effect=quality),
                  patch.object(quant_resume,"HOME",root/"resume")):
                job = quant_resume.Job("a"*32, ["--quality",mode])
                module, stage = (quant_kl,"refine") if mode == "high" else (quant_block,"refine_blocks")
                job.bind("output","IQ2_S","test","sig","tok",root,q.allocator_signature(),None)
                with patch.object(quant_resume,"active",job), patch.object(
                        module,stage,side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                    run()
                self.assertTrue(job.state["search_finished"])
                self.assertEqual(job.state["group_context"]["trial"],7)
                before = (root/"layerwise-ara.json").read_bytes()
                (root/"layerwise-ara.json").write_bytes(before.replace(b'"trial": 7',b'"trial": 8'))
                with patch.object(quant_resume,"active",quant_resume.Job(job.key)), self.assertRaisesRegex(
                        ValueError, "membership"):
                    run()
                (root/"layerwise-ara.json").write_bytes(before)
                with patch.object(quant_resume,"active",quant_resume.Job(job.key)):
                    final = run()
            report = final["rco_groups"]
            self.assertEqual(report["joint_kl_steps"],2 if mode == "high" else 0)
            if mode == "balanced":
                backward.assert_not_called()
                self.assertEqual(len(set(blocks.call_args.kwargs["selected"])),6)
                self.assertTrue(final["plan_selection"]["search"]["matrix_step_limits"])
            self.assertEqual(sum(report["measured_bytes"].values())+base["fixed_f32_bytes"],base["bytes"])
            self.assertTrue(all("group_budgets" in item for item in final["plan_selection"]["candidates"]))
            json.dumps(final,allow_nan=False)

    def test_published_tensor_size_checked_per_group(self):
        labels = {g.EMBED:"embedding", g.PREFIX+"layers.0.self_attn.o_proj.weight":"ara_attention",
                  g.PREFIX+"layers.0.mlp.down_proj.weight":"mlp"}
        budgets = {"embedding":{"bytes":10}, "ara_attention":{"bytes":5}, "mlp":{"bytes":6}}
        tensors = [dict(name="blk.0.attn_output.weight",bytes=5),dict(name="blk.0.ffn_down.weight",bytes=6)]
        quality = dict(layers=[dict(tensors=tensors)],
                       shared=dict(tensors=[dict(name="token_embd.weight",bytes=10)]))
        self.assertEqual(g.verify_payload(quality,budgets,labels)["ara_attention"],5)
        tensors[0]["bytes"], tensors[1]["bytes"] = 6, 5
        with self.assertRaisesRegex(ValueError,"payload"):
            g.verify_payload(quality,budgets,labels)
