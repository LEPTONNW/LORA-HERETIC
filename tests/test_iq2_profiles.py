# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the real RCO allocator on CPU with synthetic sensitivity values."""
import json
import math
import runpy
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from heretic import quantization as q
from heretic.quant_budget import check_iq2_plan, gguf_profile, iq2_floors, parse_bpw


def shapes():
    # Matrix sizes only. No model, capture, GPU or real GGUF is opened.
    for layer in range(60):
        full = layer % 6 == 5
        prefix = f"model.language_model.layers.{layer}."
        for key in ("down", "up", "gate"):
            yield layer, prefix + f"mlp.{key}_proj.weight", 5376 * 21504
        for key in ("q", "o"):
            yield layer, prefix + f"self_attn.{key}_proj.weight", 5376 * (16384 if full else 8192)
        for key in (("k",) if full else ("k", "v")):
            yield layer, prefix + f"self_attn.{key}_proj.weight", 5376 * (2048 if full else 4096)
    yield 60, "model.language_model.embed_tokens.weight", 5376 * 262144


@contextmanager
def synthetic_allocator(work):
    import numpy as np
    import torch

    sizes = {"IQ2_S": (256, 82), "IQ3_S": (256, 110), "Q4_0": (32, 18),
             "Q5_0": (32, 22), "Q8_0": (32, 34)}
    rows = []
    for layer, name, n in shapes():
        errors = [(.1 + layer / 1000) / (i + 1) for i in range(len(sizes))]
        rows.append(dict(layer=layer, name=name, n=n, influence=1,
                         train_batches=[[x, x * .9] for x in errors],
                         types={k: dict(nmse=x, validation=x) for k, x in zip(sizes, errors)}))
    (work / "sensitivity.json").write_text(json.dumps(rows))
    dense = ModuleType("dense31")
    dense.__dict__.update(
        work=work, pre="model.language_model.", torch=torch, np=np, math=math, json=json,
        hdr={"model.language_model.dummy": {"shape": [q.MODELSIZE - 256]}},
        gguf=SimpleNamespace(GGML_QUANT_SIZES=sizes, GGMLQuantizationType={k:k for k in sizes}),
        savejson=lambda path, data: path.write_text(json.dumps(data)),
    )
    modules = {"dense31": dense, "quality_data31": SimpleNamespace(SEED=1, RCO_STEPS=6),
               "iq31": SimpleNamespace(types=[SimpleNamespace(name=k) for k in sizes])}
    threads = torch.get_num_threads()
    try:
        with patch.dict(sys.modules, modules), torch.random.fork_rng(devices=[]):
            yield runpy.run_path(str(q.TOOLS / "allocate31.py"))["solve"]
    finally:
        torch.set_num_threads(threads)


class IQ2Profiles(TestCase):
    def test_separate_catalog_entries_with_the_same_filename(self):
        with TemporaryDirectory() as tmp, patch.multiple(
            q, ROOT=Path(tmp).resolve(), QUANTIZATION=Path(tmp).resolve() / "quantization",
            CACHE=Path(tmp).resolve() / "cache",
        ):
            for profile, target in (("IQ2_S", 2.75), ("IQ2_S_M", 2.90)):
                self.assertIn(profile, q.RCO)
                self.assertEqual(q.TARGETS[profile], target)
                self.assertEqual(gguf_profile(profile), "IQ2_S")
                path = q.destination("example", profile)
                self.assertEqual(path.parent.name, profile)
                path.parent.mkdir(parents=True)
                path.write_bytes(b"GGUF")
                meta = dict(model="gemma4-31b", profile=profile, actual_bpw=target,
                            size=4, id=q.file_key(path))
                path.with_suffix(".gguf.json").write_text(json.dumps(meta))
            entries = [record for record, _, _ in q.models()]
            self.assertEqual({r["profile"]: r["bpw"] for r in entries},
                             {"IQ2_S": 2.75, "IQ2_S_M": 2.90})
            self.assertEqual(len({r["id"] for r in entries}), 2)

    def test_rco_plan_isolation_and_floor(self):
        self.assertEqual(parse_bpw("IQ2_S", "2.75"), 2.75)
        with self.assertRaises(ValueError):
            parse_bpw("IQ2_S_M", "2.75")
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            for profile, other in (("IQ2_S", "IQ2_S_M"), ("IQ2_S_M", "IQ2_S")):
                target = q.TARGETS[profile]
                plan = solve(profile, target)
                file = Path(tmp) / f"plan-{profile}.json"
                self.assertTrue(q.current_plan(file, profile))
                self.assertFalse(q.current_plan(file, other, target_bpw=target))
                self.assertTrue(0 <= target - plan["payload_bpw"] < .001)
                if profile == "IQ2_S":
                    with self.assertRaises(ValueError):
                        check_iq2_plan(plan["plan"])
                else:
                    self.assertEqual(len(check_iq2_plan(plan["plan"])), 53)
                    weakened = {**plan["plan"], next(iter(iq2_floors())): "IQ2_S"}
                    plan["alternative"] = dict(plan, plan=weakened)
                    file.write_text(json.dumps(plan))
                    self.assertFalse(q.current_plan(file, profile))
            self.assertTrue(q.current_plan(Path(tmp) / "plan-IQ2_S.json", "IQ2_S"))
