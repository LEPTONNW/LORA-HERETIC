# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline tests for the FineWeb training mix, no model files required."""
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_block as qb, quant_calibration as cal
from heretic.quantization import TOOLS


class CalibrationTests(TestCase):
    def test_new_joint_and_kl_window_coverage(self):
        from collections import Counter
        from heretic import quant_plus_mix as mix, quant_plus as plus
        from heretic.quant_teacher import required_bytes
        for mode, count in (("balanced",2000),("high",4000)):
            self.assertEqual(plus.JOINT_WINDOWS[mode],count)
            budget = plus.SinglePass(count)
            self.assertEqual(budget.steps,count//4)
            self.assertEqual(budget.tokens,1024*count)
            visited=[]
            for step in range(budget.steps):
                start,n,offset,sizes=budget.cohort(step)
                self.assertLessEqual(n,128)
                self.assertEqual(sizes,(1024,)*4)
                visited.extend(range(start+offset,start+offset+len(sizes)))
            self.assertEqual(visited,list(range(count)))
            order=mix.schedule(count)
            chats=mix._chat_rows(order)
            self.assertEqual(len(chats),count//2)
        info=dict(recipe=cal.LARGE,mode="high",tokens=4096000,tokens_per_window=1024,
                  sha256="test",seed=cal.SEED,chat_windows=chats,chat_positions=cal.chat_positions(),
                  chat_length=cal.CHAT_LENGTH,chat_prefix=cal.CHAT_PREFIX,languages=dict(Counter(order)),
                  windows=dict(Counter("code" if k in mix.sources.CODE else k for k in order)))
        schedule=cal.kl_schedule(info,32)
        self.assertEqual(sorted(i for b in schedule["batches"] for i in b),list(range(count)))
        self.assertTrue(all(len(b)==125 for b in schedule["batches"]))
        self.assertEqual(len(set(schedule["comparison"])),16)
        job=SimpleNamespace(state={"kl_calibration":info})
        self.assertEqual(required_bytes(job,262144),512*2**20)
        job.state["full_joint_teacher"]=True
        self.assertEqual(required_bytes(job,262144),125*2**30)
        with self.assertRaises(ValueError):
            cal.kl_schedule(dict(info,chat_windows=chats[:-1]),32)

    def test_only_new_hq_and_balance(self):
        for mode, percent, old, enabled in (
                ("balanced", None, False, True), ("high", None, False, True),
                ("high", None, True, False), ("balanced", None, True, False),
                ("high", 1, False, False), ("fast", None, False, False)):
            job = SimpleNamespace(state={"identity": {}, "stage": "KL 30/32"} if old else {})
            cal.enable_for_new_job(job, mode, percent)
            self.assertEqual("joint_recipe" in job.state, enabled)
            self.assertEqual("kl_recipe" in job.state, mode == "high" and not old)
            if old or mode == "fast":
                self.assertNotIn("search_seconds", job.state)
            else:
                self.assertEqual(job.state["search_seconds"], 18000 if mode == "balanced" else 36000)
                self.assertEqual(job.state.get("joint_recipe",job.state.get("kl_recipe")), cal.LARGE)

    def test_preserve_old_joint_only_checkpoint_and_separate_plus(self):
        for percent, resumed in ((None, True), (None, False), (10, False)):
            state = dict(identity={}, joint_recipe=cal.RECIPE) if resumed else {}
            job = SimpleNamespace(state=state, save=state.update)
            cal.enable_for_new_job(job, "high", percent)
            state["identity"] = {"tokenizer":"test"}
            info = dict(sha256="abc", web_tokens=196608, tokens=266240, tokenizer="test")
            with patch.object(cal, "build", return_value=(("data",), info)) as build:
                cal.prepare(job, Path("."), "high")
                build.assert_called_once()
                self.assertEqual(build.call_args.kwargs["recipe"],cal.RECIPE if resumed else cal.LARGE)
                self.assertEqual(hasattr(job, "kl_data"), not resumed)
                self.assertEqual(hasattr(job, "joint_data"), percent is None)
                if not resumed:
                    state["kl_calibration"] = {"sha256": "mismatch"}
                    with self.assertRaisesRegex(ValueError, "differs from the checkpoint"):
                        cal.prepare(job, Path("."), "high")

    def test_topic_needs_multiple_terms(self):
        self.assertIsNone(cal.topic("software "*50))
        self.assertEqual(cal.topic("Calculus, algebra and probability"), "math")
        self.assertEqual(cal.topic("Microprocessors, circuits and software"), "engineering")
        self.assertEqual(cal.topic("Proteins, cells and enzymes"), "science")
        self.assertEqual(cal.topic("History, culture and literature"), "general")

    def test_cache_is_offline_after_first_download(self):
        from tokenizers import Tokenizer, models
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            Tokenizer(models.WordLevel({str(n):n for n in range(256)})).save(str(root/"tokenizer.json"))
            counter = iter(range(192))
            pools = {k: [([next(counter)]*1024, [0, i, 4., "sha"]) for i in range(n)]
                     for k, n in cal.WEB.items()}
            with patch.object(cal, "download", return_value=(pools, {})) as remote:
                _, _, created = cal.web_cache(root, root/"cache")
                _, _, cached = cal.web_cache(root, root/"cache")
                self.assertEqual(created, cached)
                remote.assert_called_once()
                path = next((root/"cache").glob("*.safetensors"))
                with path.open("r+b") as f:
                    f.seek(-1, 2)
                    f.write(b"\xff")
                with self.assertRaisesRegex(ValueError, "Invalid FineWeb"):
                    cal.web_cache(root, root/"cache")

    def test_modes_share_data_skip_validation_and_normalize_last_draw(self):
        class Encoder:
            def encode(self, text, add_special_tokens=False):
                return SimpleNamespace(ids=list(map(ord, text)))
        it = iter(range(1,193))
        web = {k: np.asarray([[next(it)]*1024 for _ in range(n)], dtype="<i4") for k,n in cal.WEB.items()}
        stub = (Encoder(), web, dict(license="ODC-By", topics="heuristic", tokenizer="test"))
        selected = {}
        with patch.object(cal, "web_cache", return_value=stub), patch.object(sys, "path", [str(TOOLS), *sys.path]):
            for mode, n in (("high", 260), ("balanced", 130)):
                arrays, info = cal.build(Path("."), mode, recipe=cal.RECIPE)
                self.assertEqual(info["tokens"], n*1024)
                self.assertEqual(info["web_tokens"], 196608 if n == 260 else 98304)
                selected[mode] = {row.tobytes() for row in arrays[0]}
                job = SimpleNamespace(state=dict(joint_recipe=cal.RECIPE, joint_calibration=info), joint_data=arrays)
                orig = torch.arange(10*1024).view(10,1024)
                ids, pos, seg, count = qb.mixed_windows(job, mode == "balanced", orig, orig, orig)
                self.assertEqual(count, n)
                for t in (ids, pos, seg):
                    self.assertTrue(torch.equal(t[-2:], orig[-2:]))
                change = seg[:n,1:] != seg[:n,:-1]
                self.assertTrue(torch.equal(pos[:n,1:], torch.where(change, 0, pos[:n,:-1]+1)))
                s = qb.Streams(None,None,pos,seg,count,single_pass=True)
                batches = [s.batch(i) for i in range(math.ceil(n/4))]
                self.assertEqual([j for batch in batches for j in batch], list(range(n)))
                self.assertEqual(len(batches[-1]), 4 if n == 260 else 2)
                if mode == "high":
                    plan = cal.kl_schedule(info, 32)
                    batches = plan["batches"]
                    self.assertEqual(sorted(i for b in batches for i in b), list(range(260)))
                    self.assertEqual(sorted(map(len, batches)), [8]*28+[9]*4)
                    self.assertEqual(len(set(plan["comparison"])), 7)
                    self.assertEqual(sum(len(b)*1024 for b in batches), 266240)
                    # The artificial web rows are a single repeated token.
                    for b in batches:
                        self.assertEqual(sum(len(set(arrays[0][i])) == 1 for i in b), 6)
                    self.assertEqual(sum(len(set(arrays[0][i])) == 1 for i in plan["comparison"]), 4)
                info["sha256"] = "invalid"
                with self.assertRaisesRegex(ValueError, "differs from the checkpoint"):
                    cal.prepare(job, Path("."), mode)
        self.assertTrue(selected["balanced"] < selected["high"])
