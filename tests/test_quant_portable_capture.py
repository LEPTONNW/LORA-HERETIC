# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiny local models only. No downloads or installed user checkpoints."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaModel

from heretic import quant_portable_capture as cap
from heretic.layer_stream import Checkpoint


def sample(folder):
    cfg = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2,
                      vocab_size=32, max_position_embeddings=64, use_cache=False)
    cfg.save_pretrained(folder)
    model = LlamaModel(cfg).eval()
    state = {"model." + k: v for k, v in model.state_dict().items()}
    state["lm_head.weight"] = torch.randn(32, 32)
    save_file(state, folder / "model.safetensors")
    return model, Checkpoint(folder)


class PortableCaptureTests(TestCase):
    def test_paged_forward_matches_model_and_masks_and_projection(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            base, store = sample(folder)
            with torch.inference_mode():
                model = cap.StreamingModel(folder, store, "cpu")
                ids = torch.randint(0, 32, (2, 8))
                mask = torch.ones_like(ids)
                mask[1, 4:] = 0
                observed = cap._Collector()
                got = model.forward(ids, observed, attention_mask=mask)
                expected = base(input_ids=ids, attention_mask=mask).last_hidden_state
                torch.testing.assert_close(got, expected)
                self.assertIn("model.layers.0.mlp.down_proj.weight", observed.keys)
                self.assertTrue(all(p.is_meta for p in model.model.parameters()))
                head = model.weight(model.head)
                self.assertEqual(tuple(model.project(got, weight=head).shape), (2, 8, 32))
                torch.testing.assert_close(model.project(got, 1, 7), (expected@head.T)[:, :, 1:7])

    def test_checkpoint_gradients_and_pager_cleanup(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            _, store = sample(folder)
            model = cap.StreamingModel(folder, store, "cpu")
            ids = torch.randint(0, 32, (2, 8))
            def gradient(recompute):
                scale = torch.tensor(.98, requires_grad=True)
                model.transform = lambda key, x: x * scale if ".mlp." in key else x
                value = model.forward(ids, checkpoint=recompute).float().sin().sum()
                value.backward()
                self.assertTrue(all(p.is_meta for p in model.model.parameters()))
                self.assertIsNotNone(scale.grad)
                return scale.grad
            torch.testing.assert_close(gradient(True), gradient(False))
            def fail(key, tensor):
                if ".layers.1." in key:
                    raise RuntimeError("intentional")
            model.transform = fail
            with self.assertRaisesRegex(RuntimeError, "intentional"):
                model.forward(ids)
            self.assertTrue(all(p.is_meta for p in model.model.parameters()))
            self.assertTrue(all("forward" not in vars(block) for block in model.blocks))

    def test_fused_moe_observation_and_heldout_separation(self):
        collector = cap._Collector()
        tensor = torch.randn(5, 32, 16)
        key = "model.layers.0.mlp.experts.gate_up_proj"
        with cap._Observe({tensor.untyped_storage().data_ptr(): (key, 16)}, collector):
            for x in (torch.ones(24, 16), torch.ones(210,16)):
                torch.nn.functional.linear(x, tensor[2])
            collector.dev = True
            torch.nn.functional.linear(torch.full((200, 16), 9.), tensor[1])
        stat = collector.stats[collector.keys[key]]
        self.assertEqual(stat.count, [234, 200])
        data = stat.result()
        self.assertTrue(np.all(data["h"] == 1))
        self.assertTrue(np.all(data["z"] == 1))
        self.assertTrue(np.all(data["validation"] == 9))

    def test_capture_cache_and_binding(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            (folder / "tokenizer.json").write_text("{}")
            _, store = sample(folder)
            work = folder / "stats"
            rows = np.random.default_rng(0).integers(0, 32, (6,8), dtype="<i4")
            args = (folder, store, work, "tiny", "fast", None, None)
            with (patch.multiple(cap, TRAIN=4, DEV=2, LENGTH=8, ROOT=folder),
                  patch("torch.cuda.is_available", return_value=False),
                  patch("heretic.quant_plus_mix.collect_mix",
                        return_value=(rows, None, ["test"]*6, {}, [], {}, {})) as fetch):
                mapping, info = cap.capture(*args)
                self.assertTrue(info["available"])
                self.assertEqual(len(mapping), 14)
                train, valid = cap.calibration_rows(work)
                self.assertTrue(np.array_equal(train.numpy(), rows[:4]))
                self.assertTrue(np.array_equal(valid.numpy(), rows[4:]))
                self.assertEqual(cap.capture(*args), (mapping, info))
                self.assertEqual(fetch.call_count, 1)
                file = next(iter(mapping.values()))
                file.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    cap.capture(*args)

    def test_missing_local_graph_does_not_fabricate_data(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            (folder / "config.json").write_text(json.dumps({"model_type": "heretic_test_no_graph"}))
            (folder / "tokenizer.json").write_text("{}")
            save_file({"t.weight": torch.ones(8, 8)}, folder/"model.safetensors")
            with patch("heretic.quant_plus_mix.collect_mix") as fetch:
                mapping, info = cap.capture(folder, Checkpoint(folder), folder/"cache",
                                            "tiny", "fast", None, None)
            self.assertEqual(mapping, {})
            self.assertFalse(info["available"])
            self.assertIn("Text graph", info["reason"])
            fetch.assert_not_called()
