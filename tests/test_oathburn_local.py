# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic checks. Never load study questions or real GPU weights."""
from contextlib import nullcontext
import hashlib
import json
from types import SimpleNamespace as NS
from unittest import TestCase, mock

import torch
from safetensors.torch import load_file, save_file

from heretic import oathburn_recipe as recipe, history_export as hx
from heretic.layer_stream import Checkpoint, AdapterFactors
from heretic.trial_controls import StopLimits, whitespace_extension, merged_weights


class LocalChecks(TestCase):
    def test_layer_targets(self):
        from heretic.trial_controls import select_modules
        layer = torch.nn.Module()
        layer.experts = torch.nn.ModuleList([torch.nn.Linear(2, 4) for _ in range(3)])
        pattern = {"mlp.down_proj": ["experts.*", "experts.1"]}
        self.assertEqual(select_modules(layer, pattern, 4)["mlp.down_proj"], list(layer.experts))
        for item in [dict(pattern, duplicate=["experts.1"]), {"other": ["missing"]},
                     {"bad": ["experts"]}]:
            with self.assertRaises(ValueError):
                select_modules(layer, item, 4)
        with self.assertRaises(ValueError):
            select_modules(layer, pattern, 5)

    def test_geometry_and_routing(self):
        from heretic.residual_analysis import geometry, summarize
        x = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        m, _ = geometry(x)
        self.assertEqual(m["silhouette"], 1)
        self.assertEqual(m["cos"], 0)
        self.assertEqual([sum(b) for b in m["pca"]], [2, 2])
        self.assertIsNone(geometry(torch.zeros_like(x))[0]["cos"])
        diag = dict(hidden=[x.repeat(1, 2), -x.repeat(1, 2)],
                    routes=[torch.tensor([[0, 1], [0, 2], [2, 1], [2, 1]])] * 2)
        parts = {k: {0: (None, x.repeat(2, 1))} for k in ("attn.o_proj", "mlp.down_proj")}
        summary = summarize(diag, parts, ["ARA OFF", "ARA ON"], 2, 2, 3)
        self.assertAlmostEqual(summary["comparisons"]["ARA OFF / ARA ON"], -1)
        self.assertEqual(summary["groups"]["ARA OFF"]["experts"], [[2,1,1],[0,2,2]])
        json.dumps(summary, allow_nan=False)
        with self.assertRaises(ValueError):
            summarize(diag, parts, ["ARA OFF", "ARA ON"], 2, 2, 2)

    def test_diagnostic_hooks_use_only_last_token(self):
        from heretic.layer_capture import _capture
        from heretic.residual_analysis import summarize
        class Gate(torch.nn.Module):
            def forward(self, x):
                return None, None, x[:, :1].long()

        attn, mlp, gate = torch.nn.Identity(), torch.nn.Identity(), Gate()
        layer = NS(mlp=NS(gate=gate))
        text = NS(config=NS(layer_types=["linear_attention"]), layers=[layer])
        stream = NS(text=text, device=torch.device("cpu"), qwen4=True)
        model = NS(layer_stream=stream, get_layer_modules=lambda _: {
            "attn.o_proj": [attn], "mlp.down_proj": [mlp]})
        x = torch.tensor([[[2.,1.],[0.,1.]], [[2.,1.],[0.,1.]],
                          [[2.,1.],[1.,0.]], [[2.,1.],[1.,0.]]])
        def layer_pass(text, layer, state, *args):
            gate(state.flatten(0,1))
            mlp(state.flatten(0,1))
            return attn(state)
        diag = dict(hidden=[], routes=[])
        states = NS(get=lambda i, dev: x[2*i:2*i+2], put=mock.Mock())
        with mock.patch("heretic.qwen4_stream.forward_layer", side_effect=layer_pass):
            parts = _capture(model,0,[dict(attention_mask=torch.ones(2,2))]*2,
                             states,True,diagnostics=diag)
        row = summarize(diag,parts,["one"],2,1,3)["groups"]["one"]
        self.assertEqual(row["experts"],[[2,0,0],[0,2,0]])
        self.assertEqual(row["attn"],1)
        self.assertEqual(row["mlp"],1)
        self.assertEqual(states.put.call_count,2)
        self.assertFalse(any(m._forward_hooks for m in (attn,mlp,gate)))

    def test_controls(self):
        from optuna.trial import TrialState
        self.assertEqual(whitespace_extension(["\n\nA", "\n\nB"]), "\n\n")
        for items in [["Sure, A","Sure, B"],["<think>A","<think>B"],[],["\nYes","\nYes"]]:
            self.assertEqual(whitespace_extension(items), "")
        with self.assertRaises(ValueError):
            StopLimits({"unknown": 1}, 5)
        s = mock.Mock()
        limits = StopLimits({"KL divergence": .04, "Refusals": .04}, None)
        t = NS(state=TrialState.COMPLETE, user_attrs={"scores":[
            dict(name="KL divergence",score=dict(value=.02)),dict(name="Refusals",score=dict(value=.05))]})
        limits.after(s,t)
        s.stop.assert_not_called()
        t.user_attrs["scores"][1]["score"]["value"] = .03
        limits.after(s,t)
        self.assertEqual(limits.reason,"score_limits")
        s.stop.assert_called_once()
        timed = StopLimits({},1)
        timed.deadline = 0
        timed.after(s,t)
        self.assertEqual(timed.reason,"time_limit")

    def test_solver_streaming_matches_full(self):
        from heretic.modifiers.ara import ARA, Parameters, Settings
        from heretic.plugin import Context
        torch.manual_seed(123)
        torch.set_num_threads(1)
        targets, entries, batches = {}, {}, {}
        def modules(i):
            return {key:[targets[k]] for key,k in zip(("attn.o_proj","mlp.down_proj"),recipe.target_names(i))}
        for i in (16,17):
            for key in recipe.target_names(i):
                targets[key] = NS(base_layer=torch.nn.Linear(6,4,bias=False),
                    lora_A={"default":torch.nn.Linear(6,50,bias=False)},
                    lora_B={"default":torch.nn.Linear(50,4,bias=False)},
                    scaling={"default":1})
                targets[key].lora_B["default"].weight.data.zero_()
                entries[key] = NS(shape=(4,6))
            batches[i]={}
            for c, (mod,) in modules(i).items():
                x = torch.randn(32,6)
                batches[i][c] = {0:(x,mod.base_layer(x).detach())}
        model = NS(get_layer_modules=modules,layer_stream=NS(projections=targets,store=NS(entries=entries)))
        cfg = NS(seed=recipe.SEED)
        ctx = Context(settings=cfg,model=model)
        solver = ARA(heretic_settings=cfg,settings=Settings(n_optimization_steps=1,max_iter=2))
        gen = torch.Generator().manual_seed(recipe.SEED)
        good, bad, refs = {}, {}, {}
        for i in batches:
            refs.update(recipe.fit_one(ctx,solver,batches[i],i,16,gen))
            good.update(solver.good_module_io)
            bad.update(solver.bad_module_io)
        solver.good_module_io,solver.bad_module_io = good,bad
        for m in targets.values():
            m.lora_B["default"].weight.data.zero_()
        with torch.no_grad():
            solver.modify_model(ctx,Parameters(**(recipe.PARAMETERS | {"end_layer_index":18})))
        for k,m in targets.items():
            self.assertTrue(torch.equal(m.lora_A["default"].weight,refs[k].a))
            self.assertTrue(torch.equal(m.lora_B["default"].weight,refs[k].b))

    def test_export(self):
        import tempfile
        from pathlib import Path
        d=Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        src=d/"models"
        src.mkdir()
        text=dict(num_hidden_layers=40, hidden_size=2048, moe_intermediate_size=512,
                  num_experts=256,num_experts_per_tok=8,split_ngram_parts=128,ple_layer_ids=[2],hc_count=4)
        (src/"config.json").write_text(json.dumps(dict(model_type="qwen4_moe",text_config=text)))
        (src/"tiktoken.model").write_bytes(b"mock")
        tensors={k:torch.ones(3,4,dtype=torch.bfloat16) for i in range(40) for k in recipe.target_names(i)}
        tensors["mtp.test"]=torch.tensor([9.],dtype=torch.bfloat16)
        save_file(tensors, src/"model.safetensors")
        store=Checkpoint(src)
        run="1"*32
        sig=store.signature
        journal=d/"models.jsonl"
        settings=dict(model=str(src),max_shard_size=8192,trial_format="BF16",layer_run_id=run)
        meta=dict(settings=json.dumps(settings),layer_model=sig,finished=True)
        journal.write_bytes(json.dumps(dict(op_code=2,user_attr=meta)).encode()+b"\n")
        before=journal.read_bytes()
        refs=d/"references"
        refs.mkdir()
        note=refs/"Trial-102.json"
        data=recipe.reference(run,sig)
        note.write_text(json.dumps(data))
        def send(kind):
            return hx.export(102,run,sig,"BF16",kind,lambda *a,**kw: None,
                             reference_sha256=hashlib.sha256(note.read_bytes()).hexdigest())
        self.enterContext(mock.patch.multiple(hx,MODEL=src,OUTPUT=d/"output",active_journal=lambda:journal))
        projections={k:AdapterFactors(torch.ones(50,4),torch.ones(3,50)) for i in recipe.LAYERS for k in recipe.target_names(i)}
        fit=self.enterContext(mock.patch.object(recipe,"refit",return_value=projections))
        self.assertEqual(len(projections),46)
        with mock.patch.object(hx.shutil,"disk_usage",return_value=NS(free=20)):
            with self.assertRaises(OSError):
                send("merged")
        fit.assert_not_called()
        a=send("adapter")
        self.assertEqual(len(load_file(a/"adapter_model.safetensors")),92)
        m=send("merged")
        out=Checkpoint(m)
        record=json.loads((m/"layerwise-ara.json").read_bytes())
        self.assertIsNone(record["scores"])
        self.assertFalse(record["evaluated"])
        self.assertEqual(record["plan"]["edited_tensors"],sorted(projections))
        self.assertEqual(set(out.entries),set(tensors))
        for name,tensor in tensors.items():
            self.assertTrue(torch.equal(out.entries[name].load(torch.device("cpu"),tensor.dtype,None),
                                        tensor+(50 if name in projections else 0)))
        data["reference_settings"]=dict(recipe.RECIPE,rank=20)
        note.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            send("adapter")
        self.assertEqual(journal.read_bytes(),before)
        mod=NS(lora_A={"default":NS(weight=torch.ones(50,4))},lora_B={"default":NS(weight=torch.ones(3,50))},
               scaling={"default":1})
        cache=mock.Mock()
        mgr=NS(store=store,projections={k:mod for k in projections},qwen4=True,cache=cache,
               populate_cache=lambda:None,text_weights=lambda e:nullcontext(seen.update(e)))
        seen={}
        with merged_weights(NS(layer_stream=mgr,model=NS(disable_adapter=nullcontext)),d):
            for key in projections:
                self.assertTrue(torch.equal(seen[key].load(torch.device("cpu"),torch.bfloat16,None),tensors[key]+50))
