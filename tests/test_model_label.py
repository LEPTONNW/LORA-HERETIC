# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from heretic.tui_status import model_label


class ModelLabelTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.config = self.folder / "config.json"

    def label(self, **config):
        self.config.write_text(json.dumps(config), encoding="utf-8")
        return model_label(self.folder)

    def test_swapping_models_in_place(self):
        qwen = dict(num_hidden_layers=40, hidden_size=2048, num_experts=256, num_experts_per_tok=8)
        self.assertEqual(self.label(model_type="qwen4_moe", text_config=qwen), "Qwen4 35B A3B")
        self.assertEqual(self.label(model_type="gemma4", text_config={"num_hidden_layers": 60},
                                    _name_or_path="google/gemma-4-31b-it"), "Gemma 4 31B IT")
        self.assertEqual(self.label(model_type="qwen4_moe", text_config={**qwen, "num_experts": 128}),
                         "Qwen4 MoE")
        self.assertEqual(self.label(model_type="gemma4_text", num_hidden_layers=60,
                                    enable_moe_block=True), "Gemma 4")

    def test_incomplete_metadata_and_local_paths(self):
        self.assertEqual(model_label(self.folder), "—")
        self.config.write_text("{", encoding="utf-8")
        self.assertEqual(model_label(self.folder), "—")
        self.assertEqual(self.label(model_type="other", _name_or_path=r"C:\private\My-Model"), "My-Model")
        self.assertEqual(self.label(model_type="other", model_id="bad\nname"), "other")
        self.assertEqual(self.label(text_config=["invalid"]), "—")
