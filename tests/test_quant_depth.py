# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU fixtures for larger captures and the two optional IQ depth plans."""
import hashlib
import os
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_capture as cap, quant_depth as depth, quantization as q
from heretic import quant_fast as fast, quant_gemma as gemma
from heretic.quant_adjacent import neighborhoods
from heretic.quant_budget import WIDE_ORDER
from heretic.quant_plus_mix import schedule
from test_iq2_profiles import synthetic_allocator
from test_quant_wide import widen


class CaptureTests(TestCase):
    def test_cache_version_and_fresh_switch(self):
        with TemporaryDirectory() as tmp, patch.object(q, "CACHE", Path(tmp).resolve()):
            base = q._base_work("sig")
            base.mkdir()
            (base/"sensitivity.json").write_text("[]")
            old = NS(state={})
            self.assertEqual(q._capture_work("sig",old)[0],base)
            old.state["identity"] = dict(work=base.name,signature="sig")
            fresh = NS(state={})
            large = q._capture_work("sig",fresh,fresh=True)[0]
            self.assertNotEqual(large,base)
            self.assertEqual(fresh.state["capture_windows"],4000)
            fresh.state["identity"] = dict(work=large.name,signature="sig")
            self.assertEqual(q._capture_work("sig",fresh)[0],large)
            self.assertEqual(q.work_dir("sig"),base)
            large.mkdir()
            (large/"sensitivity.json").write_text("[]")
            self.assertEqual(q.work_dir("sig"),large)
            self.assertEqual(q._capture_work("sig",old)[0],base)
            self.assertTrue(q._compatible_allocator(q._BASE_TIED,q.allocator_signature()))

    def test_full_quota_and_stratified_rows(self):
        order = schedule(cap.WINDOWS)
        raw = np.arange(cap.WINDOWS*cap.LENGTH,dtype=np.int32).reshape(cap.WINDOWS,-1)
        token = NS(encode=lambda text,**kwargs:NS(ids=[1,2,3]))
        source = raw,token,order,{},[],Counter(order),Counter(order)
        with TemporaryDirectory() as tmp, patch("heretic.quant_plus_mix.collect_mix",return_value=source):
            (ids,seg,pos), info = cap.mix(None,Path(tmp).resolve(),"x")
        self.assertEqual(ids.numel(),4096000)
        self.assertEqual(info["chat_windows"],1996)
        self.assertEqual(sum(info["context_windows"].values()),4000)
        keep = cap.sample_positions(seg,8,1024,314159)
        self.assertEqual(sum(map(len,keep[:-8])),4096)
        self.assertEqual(sum(map(len,keep[-8:])),1024)
        for n, k in enumerate(keep[:-8]):
            self.assertTrue(1 <= len(k) <= 2)
            if seg[n,-1]:
                self.assertGreaterEqual(int(pos[n,k].min()),39)

    def test_spill_with_limited_host_memory(self):
        with (TemporaryDirectory() as tmp, patch.object(cap, "LENGTH",16),
              patch.object(cap, "host_room",return_value=4*cap.GIB + 2*16*32*2),
              patch.object(cap.shutil, "disk_usage",return_value=NS(free=100*cap.GIB)),
              patch.object(cap.disk_guard,"check")):
            with cap.streams(Path(tmp),6,32,2) as parts:
                self.assertEqual([(i,len(v)) for i,v in parts],[(0,2),(2,4)])
                parts[1][1].fill_(1.5)
                self.assertEqual(float(parts[1][1].sum()),3072.)
                del parts

    @torch.inference_mode()
    def test_batched_capture_masks_and_train_only_moments(self):
        from transformers.models.gemma4 import modeling_gemma4 as c
        from safetensors.torch import save_file, load_file
        cfg = c.Gemma4TextConfig(hidden_size=32, head_dim=16, global_head_dim=16,
            num_attention_heads=2,num_key_value_heads=1,num_hidden_layers=2,intermediate_size=48,
            layer_types=["sliding_attention","full_attention"],hidden_size_per_layer_input=0,
            attention_k_eq_v=True,sliding_window=32,vocab_size=128)
        cfg._attn_implementation = "sdpa"
        torch.manual_seed(6)
        weights = [c.Gemma4TextDecoderLayer(cfg,i).state_dict() for i in range(2)]
        seg = torch.zeros(6,16,dtype=torch.long)
        seg[1,8:] = 1
        pos = torch.arange(16)[None].repeat(6,1)-seg*8
        idx = [torch.tensor([j]) for j in range(6)]
        x = torch.randn(6,16,32)
        x[4:] *= 100
        with (TemporaryDirectory() as tmp, patch.multiple(cap,WINDOWS=4,LENGTH=16,SAMPLES=4),
              patch.object(c, "DEV_SAMPLES",2,create=True)):
            root = Path(tmp)
            d = NS(work=root,dev="cpu",bf=torch.float32,pre="",layerweights=lambda i,dev:weights[i],
                   read=lambda k:torch.ones(32),save_file=save_file,
                   capture_name=lambda i:root/f"{i}.safetensors")
            outputs = []
            for batch in (1,2):
                stream = [(0,x.clone())]
                cap._capture(d,c,cfg,stream,seg,pos,idx,batch,time.monotonic())
                outputs.append([load_file(path) for path in
                                [d.capture_name(0),d.capture_name(1),root/"head.safetensors"]])
            torch.testing.assert_close(outputs[0],outputs[1],atol=1e-5,rtol=1e-4)
            expected = c.Gemma4TextDecoderLayer(cfg,0)
            expected.load_state_dict(weights[0])
            mean = expected.input_layernorm(x[:4]).square().mean((0,1))
            torch.testing.assert_close(outputs[1][0]["attn_in_ms"],mean)


@patch.dict(os.environ,HERETIC_GSQ_WIDE="1",HERETIC_GSQ_LEGACY_IQ="0",
            HERETIC_GSQ_FAST_COMPARE="1",HERETIC_GSQ_ADAPTIVE="1",HERETIC_GSQ_ALIGNED="1")
class DepthTests(TestCase):
    def test_depth_is_budgeted_for_every_iq_profile_and_manual_target(self):
        from heretic.quant_budget import WIDE_PROFILES
        from heretic.quant_selection import _inspection_options
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            rows = widen(solve)
            entries = {r["name"]: NS(shape=(r["n"],)) for r in rows}
            gguf = solve.__globals__["gguf"]
            self.assertIsNone(depth.recipe("Q4_K_M", 4.85))
            self.assertFalse(depth.manual_pair("IQ3_S", 8.5, entries, gguf))
            self.assertTrue(depth.manual_pair("IQ2_M", 2.859, entries, gguf))
            self.assertTrue(q._compatible_allocator(q._IQ2_TIED, q.allocator_signature()))
            cases = [(p, q.TARGETS[p]) for p in WIDE_PROFILES] + [("IQ2_S", 2.90)]
            same_budget = {}
            for profile, target in cases:
                with self.subTest(profile=profile, target=target), patch.dict(os.environ):
                    if q.TARGETS[profile] != target:
                        os.environ["HERETIC_GSQ_DEPTH_PAIR"] = f"{profile}:{target:.4f}"
                        self.assertTrue(depth.manual_pair(profile, target, entries, gguf))
                        self.assertFalse(gemma.enabled(profile, target + .01))
                    base = solve(profile, target)
                    self.assertTrue(q.current_plan(Path(tmp)/f"plan-{profile}.json", profile,
                                                   target_bpw=target))
                    edits = [r["name"] for r in rows if 5 <= r["layer"] <= 15 and
                             r["name"].endswith(("o_proj.weight", "down_proj.weight"))]
                    for head in gemma.HEADS:
                        winner = lambda: (head, [.05]*60, True)
                        candidates = [(tag, c) for tag, c in fast.plans(
                            dict(base, depth_edited=edits), winner, rows, solve) if tag in depth.TAGS]
                        self.assertEqual([tag for tag, _ in candidates], list(depth.TAGS))
                        for tag, c in candidates:
                            self.assertEqual(c["origin"], depth.recipe(profile, target))
                            self.assertEqual(c["bytes"], base["bytes"])
                            self.assertLessEqual(c["payload_bpw"], target)
                            self.assertLess(target-c["payload_bpw"], .001)
                            plan = c["plan"]
                            self.assertEqual(plan[gemma.HEAD], head)
                            floors = c["projection_floors"]
                            self.assertEqual(_inspection_options(profile, c)["decoder_floors"], floors)
                            self.assertEqual(len(floors), 410)
                            if target == 2.90:
                                key = (head, tag)
                                if profile == "IQ2_M":
                                    same_budget[key] = (plan, floors)
                                    self.assertNotIn("Q8_0", floors.values())
                                else:
                                    self.assertEqual(same_budget[key], (plan, floors))
                            for key in edits:
                                old = base["projection_floors"].get(key, gemma.minimum(profile))
                                self.assertGreaterEqual(WIDE_ORDER.index(floors[key]), WIDE_ORDER.index(old))
                            names = {f"blk.{r['layer']}.{depth.role(r['name'])}.weight": plan[r["name"]]
                                     for r in rows[:-1]}
                            names["token_embd.weight"] = head
                            gemma.validate(profile, names, gguf=True, floors=floors)
                            excluded = {k for k, v in floors.items() if plan[k] == v}
                            for move in neighborhoods(rows, plan, excluded, profile):
                                gemma.validate(profile, {**plan, **move}, floors=floors)

    def test_scaled_prior_and_reference_layout(self):
        import json
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            rows = widen(solve)
            base = solve("IQ2_S", 2.75)
            args = (rows, base["projection_floors"], [.05]*60, set())
            _, old = depth.proposal(*args, wide=False)
            _, scaled = depth.proposal(*args, wide=False, profile="IQ2_S", target=2.90)
            for key in old:
                self.assertAlmostEqual(scaled[key], old[key]*2.9/2.75)
            self.assertEqual(depth.recipe("IQ2_S", 2.75), depth.RECIPE)
            self.assertEqual(depth.recipe("IQ2_S", 2.90), depth.SCALED)
            expected = ["540704fdc66cf12c6b8285c9590334eef50717ed90923e9e81a2b21c908e6953",
                        "eca4e755d8d45cc600aa4acff1fcb2f54b6fbf466b5b56a4d1253ac0dc243168",
                        "0f37bbbd9aa60e70ed3c652fe61e20a1ce52e5c4c2c9746e0ce69fc2cef5eeb7",
                        "bce99ddfb1bec87727521ccbdae748cde121cdabae86f3df7b32702943e2bde0"]
            actual = []
            for head in gemma.HEADS:
                for tag, layout in fast.plans(dict(base, depth_edited=[]),
                                              lambda: (head, [.05]*60, True), rows, solve):
                    if tag in depth.TAGS:
                        actual.append(hashlib.sha256(json.dumps(layout["plan"], sort_keys=True).encode()).hexdigest())
            self.assertEqual(actual, expected)

    def test_publish_and_resume_use_selected_depth_floors(self):
        from heretic import quant_resume, quant_selection as selection
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            root = Path(tmp).resolve()
            rows = widen(solve)
            base = solve("IQ2_S", 2.75)
            variants = fast.plans(dict(base, depth_edited=[]), lambda: ("Q3_K", [.05]*60, True), rows, solve)
            layout = next(plan for tag, plan in variants if tag == "fast_depth")
            names = {f"blk.{r['layer']}.{depth.role(r['name'])}.weight": layout["plan"][r["name"]]
                     for r in rows[:-1]}
            names["token_embd.weight"] = layout["plan"][gemma.HEAD]
            with self.assertRaises(ValueError):
                gemma.validate("IQ2_S", names, gguf=True)

            def inspect(path, profile, *, target_bpw, decoder_floors=None):
                self.assertEqual(decoder_floors, layout["projection_floors"])
                gemma.validate(profile, names, gguf=True, floors=decoder_floors)
                return {"plan": names}

            data = b"sealed fast candidate"
            digest = hashlib.sha256(data).hexdigest()
            result = dict(plan=names, projection_floors=layout["projection_floors"], target_bpw=2.75)
            with (patch.object(quant_resume, "HOME", root),
                  patch.dict(sys.modules, export31=NS(inspect=inspect))):
                job = quant_resume.Job("a"*32, ["output", "IQ2_S", "sample"])
                job.folder.mkdir()
                job.state.update(slot="b", digest=digest, fast_finished=True)
                target = job.path("publish.part")
                with patch.object(quant_resume, "active", job), job.path("b.part").open("w+b") as winner:
                    winner.write(data)
                    winner.flush()
                    selection._publish_bytes(winner, target, "IQ2_S", result)
                    self.assertEqual(result.pop("sha256"), digest)
                    # An unchanged staged file must not be opened for writing on resume.
                    os.utime(target, (1000000000, 1000000000))
                    selection._publish_bytes(winner, target, "IQ2_S", result)
                    self.assertEqual(target.stat().st_mtime, 1000000000)
                    self.assertEqual(result.pop("sha256"), digest)
                    target.write_bytes(b"x" * len(data))
                    selection._publish_bytes(winner, target, "IQ2_S", result)
                    self.assertEqual(target.read_bytes(), data)
                    with self.assertRaisesRegex(ValueError, "publication mismatch"):
                        selection._publish_bytes(winner, target, "IQ2_S", dict(result, plan={}))

    def test_equal_size_guards_and_budget(self):
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            rows = widen(solve)
            base = solve("IQ2_S",2.75)
            edits = [r["name"] for r in rows if 5<=r["layer"]<=15 and
                     r["name"].endswith((".o_proj.weight",".down_proj.weight"))]
            for head in gemma.HEADS:
                plans = list(fast.plans(dict(base,depth_edited=edits),
                                        lambda:(head,[.05]*60,False),rows,solve))
                self.assertEqual([k for k,_ in plans[-2:]],list(depth.TAGS))
                for tag,candidate in plans[-2:]:
                    plan = candidate["plan"]
                    floors = candidate["projection_floors"]
                    self.assertEqual(candidate["bytes"],base["bytes"])
                    self.assertEqual(plan[gemma.HEAD],head)
                    self.assertIn("IQ2_XXS",plan.values())
                    self.assertLess(candidate["depth_stats"]["mlp_q1"],candidate["depth_stats"]["mlp_q4"])
                    self.assertGreater(candidate["depth_stats"]["attn_k"],3)
                    self.assertLessEqual(sum(v.startswith("IQ1_") for v in plan.values()),14)
                    if tag=="fast_depth":
                        self.assertFalse(any(v.startswith("IQ1_") for v in plan.values()))
                    for key in edits:
                        self.assertGreaterEqual(WIDE_ORDER.index(plan[key]),
                            WIDE_ORDER.index(base["projection_floors"].get(key,"IQ2_XS")))
                    gguf = {f"blk.{r['layer']}.{depth.role(r['name'])}.weight":plan[r["name"]]
                            for r in rows[:-1]}
                    gguf["token_embd.weight"] = head
                    gemma.validate("IQ2_S",gguf,gguf=True,floors=floors)
                    excluded = {k for k,v in floors.items() if plan[k]==v}
                    for move in neighborhoods(rows,plan,excluded,"IQ2_S"):
                        gemma.validate("IQ2_S",{**plan,**move},floors=floors)
                    gguf["blk.59.ffn_down.weight"] = "IQ1_S"
                    with self.assertRaises(ValueError):
                        gemma.validate("IQ2_S",gguf,gguf=True,floors=floors)
