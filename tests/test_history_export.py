# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiny local checkpoints only. No inference, evaluation set, or network required."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import PretrainedConfig

from heretic import history_export as history
from heretic.layer_stream import Checkpoint


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = PretrainedConfig()
        self.model = nn.Module()
        text = self.model.language_model = nn.Module()
        text.layers = nn.ModuleList([nn.Module(), nn.Module()])
        first, last = text.layers
        first.linear_attn = nn.Module()
        first.linear_attn.out_proj = nn.Linear(3, 2, bias=False)
        first.mlp = nn.Module()
        first.mlp.shared_expert = nn.Module()
        first.mlp.shared_expert.down_proj = nn.Linear(3, 2, bias=False)
        last.self_attn = nn.Module()
        last.self_attn.o_proj = nn.Linear(3, 2, bias=False)
        last.mlp = nn.Module()
        last.mlp.shared_expert = nn.Module()
        last.mlp.shared_expert.down_proj = nn.Linear(3, 2, bias=False)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        raise AssertionError("Must not generate")


class HistoryExport(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.base, self.out, self.path = root / "models", root / "output", root / "models.jsonl"
        self.base.mkdir()
        self.enterContext(patch.object(history, "MODEL", self.base))
        self.enterContext(patch.object(history, "OUTPUT", self.out))
        self.enterContext(patch.object(history, "active_journal", return_value=self.path))
        self.weights = {k: torch.ones_like(v, dtype=torch.bfloat16) for k, v in Tiny().state_dict().items()}
        save_file(self.weights, self.base / "model.safetensors")
        (self.base / "config.json").write_text(json.dumps(
            dict(model_type="qwen4_moe", text_config=dict(num_hidden_layers=2))))
        (self.base / "tiktoken.model").write_bytes(b"tokenizer")
        self.signature = Checkpoint(self.base).signature
        self.run = "1" * 32
        bank = "a" * 64
        layer = root / "layers" / self.run
        layer.mkdir(parents=True)
        slot = dict(slot=1, parameters={"n": 2})
        info = dict(layer=0, bank_id=bank, choices=[dict(slot=0), slot])
        self.a = torch.tensor([[1., 2., 3.]])
        self.b = torch.tensor([[2.], [3.]])
        save_file({f"1.{key}.0.{side}": tensor.clone() for key in ("attn.o_proj", "mlp.down_proj")
                   for side, tensor in [("A", self.a), ("B", self.b)]}, layer / "layer-0000.safetensors",
                  metadata={"record": json.dumps(info)})
        fit = hashlib.sha256(json.dumps([bank, 1, "attn", {}]).encode()).hexdigest()
        save_file({"attn.o_proj.0.A": self.a, "attn.o_proj.0.B": self.b}, layer / f"fit-{fit}.safetensors",
                  metadata={"key": fit})
        self.plan = dict(bank_id=bank, stage=3, layers=[dict(slot, mode="both"),
                         dict(slot=-1, mode="attn", parameters={}, fit=fit)])
        cfg = dict(model=str(self.base), max_shard_size=24, trial_format="BF16", layer_run_id=self.run,
                   modifier=dict(StagedARA=dict(lora_rank=1, bank_id=bank)))
        rows = [dict(op_code=2, user_attr=dict(settings=json.dumps(cfg), layer_model=self.signature)),
                dict(op_code=8, trial_id=1, user_attr=dict(index=22, parameters={}, scores=[1])),
                dict(op_code=6, trial_id=1, state=3, datetime_complete="2026-01-01"),
                dict(op_code=8, trial_id=5, user_attr=dict(index=22, parameters=self.plan, scores=[2])),
                dict(op_code=6, trial_id=5, state=1, datetime_complete="2026-01-02"),
                dict(op_code=8, trial_id=6, user_attr=dict(index=23, parameters=self.plan, scores=[3]))]
        self.path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows) + b'{"op_co')
        self.events = []

    def save(self, kind, trial=22):
        return history.export(trial, self.run, self.signature, "BF16", kind,
                              lambda event, **kw: self.events.append((event, kw)))

    def test_loadable_adapter_and_exact_merged_weights(self):
        before = self.path.read_bytes()
        adapter = self.save("adapter")
        self.assertTrue((adapter / "adapter_config.json").is_file())
        self.assertEqual(len(load_file(adapter / "adapter_model.safetensors")), 6)
        base = Tiny()
        base.load_state_dict(self.weights)
        loaded = PeftModel.from_pretrained(base, str(adapter), local_files_only=True).merge_and_unload()
        merged = self.save("merged")
        self.assertEqual((merged / "tiktoken.model").read_bytes(), b"tokenizer")
        self.assertEqual(len(list(merged.glob("*.safetensors"))), 2)
        tensors = {}
        for shard in merged.glob("*.safetensors"):
            tensors.update(load_file(shard))
        self.assertEqual(tensors.keys(), self.weights.keys())
        for k, w in loaded.state_dict().items():
            expected = self.weights[k] if ".1.mlp." in k else self.weights[k] + self.b @ self.a
            self.assertTrue(torch.equal(tensors[k], expected))
            self.assertTrue(torch.equal(tensors[k], w))
        self.assertIn(("weights", {"percent": 100}), self.events)
        meta = json.loads((merged / "layerwise-ara.json").read_bytes())
        self.assertEqual((meta["trial"], meta["scores"], meta["plan"]), (22, [2], self.plan))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(Checkpoint(self.base).signature, self.signature)
        again = self.save("adapter")
        self.assertNotEqual(again, adapter)
        self.assertEqual(len(list(self.out.iterdir())), 3)

    def test_reject_running_and_changed_model(self):
        with self.assertRaises(ValueError):
            self.save("adapter", 23)
        (self.base / "tiktoken.model").write_bytes(b"another tokenizer")
        with self.assertRaises(ValueError):
            self.save("merged")
        self.assertFalse(self.out.exists())

    def test_no_partial_export_visible_after_error(self):
        with patch.object(history, "save_merged", side_effect=OSError("full")):
            with self.assertRaisesRegex(OSError, "full"):
                self.save("merged")
        self.assertEqual(list(self.out.iterdir()), [])
