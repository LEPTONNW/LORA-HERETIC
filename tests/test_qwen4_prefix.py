# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU-only first-token KL prefix tests with synthetic BF16 tensors."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from heretic.layer_capture import layerwise_logits


def fake_model():
    entry = object()
    lease = NS(active=nullcontext, weights=[(entry,)])
    layers, projections = [], {}
    for i in range(5):
        adapters = [torch.nn.Linear(2, 2, bias=False).eval() for _ in range(4)]
        for adapter in adapters:
            torch.nn.init.zeros_(adapter.weight)
        for j in (0, 2):
            projections[i, j] = NS(
                training=False, merged=False, disable_adapters=False,
                active_adapters=["default"], scaling={"default": 1.0},
                lora_A={"default": adapters[j]}, lora_B={"default": adapters[j + 1]},
            )
        layers.append(NS(index=i, adapters=adapters, depth=0, active=nullcontext, weights=[(entry,)]))
    text = NS(
        training=False, rotary_emb=NS(rope_type="default"),
        config=NS(layer_types=["linear"] * len(layers), hc_count=1, vocab_size=2),
        layers=layers, embed_tokens=lambda ids: torch.stack((ids, -ids), -1).bfloat16(),
        hyper_connection_mixer=lambda x: x,
    )
    cache = NS(
        safe_mode=False, config=NS(kl_activation_ram_mib=1), device=torch.device("cpu"),
        check_host_pressure=lambda: None, ram_room=lambda: 512 * 2**20,
    )
    stream = NS(
        cache=cache, device=cache.device, qwen4=True, text=text, embedding=lease, norm=lease,
        layers=layers, head=lease, net=NS(training=False, config=NS(model_type="qwen4_moe"),
                                          lm_head=lambda x: x),
        trial_engine=None, projections=projections, dtype=torch.bfloat16,
        store=NS(signature="original", entries={"base": entry}),
    )
    return NS(
        layer_stream=stream,
        settings=NS(batch_size=2, study_checkpoint_dir=None, offload_outputs_to_cpu=False),
        encode_prompts=lambda rows: {"input_ids": torch.stack([r[0] for r in rows]),
                                     "attention_mask": torch.stack([r[1] for r in rows])},
    )


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.model = fake_model()
        self.stream = self.model.layer_stream
        self.rows = [
            (torch.tensor([0, 2, 3]), torch.tensor([0, 1, 1])),
            (torch.tensor([5, 6, 7]), torch.tensor([1, 1, 1])),
            (torch.tensor([0, 0, 1]), torch.tensor([0, 0, 1])),
        ]
        self.calls = []
        self.enterContext(patch("heretic.layer_capture.print"))
        self.enterContext(patch("heretic.layer_capture.send"))
        self.enterContext(patch("heretic.qwen4_stream.forward_layer", self.forward))
        self.change(3, 2)

    def forward(self, text, layer, x, batch, mask, positions):
        self.calls.append(layer.index)
        shift = sum(a.weight[0, 0].item() for a in layer.adapters)
        row = ((batch["input_ids"].to(x.device) * mask).sum(-1, keepdim=True) + positions).unsqueeze(-1)
        return (x + row + layer.index + shift).bfloat16()

    def change(self, index, value):
        with torch.no_grad():
            self.stream.layers[index].adapters[0].weight[0, 0] = value

    def evaluate(self):
        self.calls.clear()
        return layerwise_logits(self.model, self.rows)

    def test_matches_full_pass_after_tail_changes_without_mutating_seed(self):
        self.evaluate()
        self.assertEqual(self.stream._kl_prefix.depth, 3)
        original = [x.clone() for x in self.stream._kl_prefix.values]
        for value in (3, 7):
            self.change(3, value)
            reused = self.evaluate()
            self.assertEqual(self.calls, [3, 3, 4, 4])
            for before, after in zip(original, self.stream._kl_prefix.values, strict=True):
                self.assertTrue(torch.equal(before.view(torch.uint8), after.view(torch.uint8)))
            self.stream.cache.safe_mode = True
            reference = self.evaluate()
            self.assertEqual(self.calls[0], 0)
            self.assertTrue(torch.equal(reused.view(torch.uint8), reference.view(torch.uint8)))
            self.stream.cache.safe_mode = False
            self.evaluate()

    def test_prefix_and_input_changes_rebuild_the_cut(self):
        self.evaluate()
        self.change(1, 5)
        self.evaluate()
        self.assertEqual(self.calls[0], 0)
        self.assertEqual(self.stream._kl_prefix.depth, 1)
        self.rows[1][0][1] += 1
        self.evaluate()
        self.assertEqual(self.calls[0], 0)
        self.rows[1][1][0] = 0
        self.evaluate()
        self.assertEqual(self.calls[0], 0)
        self.model.settings.batch_size = 1
        self.evaluate()
        self.assertEqual(self.calls[0], 0)
        self.stream.layers[0].adapters[1].bias = torch.nn.Parameter(torch.ones(2))
        self.evaluate()
        self.assertIsNone(self.stream._kl_prefix)

    def test_no_reuse_for_replaced_weights_or_disabled_adapter(self):
        self.evaluate()
        self.stream.projections[0, 0].disable_adapters = True
        self.evaluate()
        self.assertIsNone(self.stream._kl_prefix)
        self.stream.projections[0, 0].disable_adapters = False
        self.evaluate()
        self.stream.embedding.weights = [(object(),)]
        self.evaluate()
        self.assertIsNone(self.stream._kl_prefix)
        self.assertEqual(self.calls[0], 0)

    def test_failure_does_not_publish_partial_cache(self):
        self.evaluate()
        self.stream.net.lm_head = lambda x: x * float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.evaluate()
        self.assertIsNone(self.stream._kl_prefix)
        self.stream.net.lm_head = lambda x: x
        with patch("heretic.qwen4_prefix.try_buffer", return_value=None):
            self.evaluate()
        self.assertIsNone(self.stream._kl_prefix)
        self.assertEqual(self.calls[0], 0)

    def test_rebuild_shallow_cache_and_discard_on_pressure(self):
        self.change(1, 5)
        self.evaluate()
        self.assertEqual(self.stream._kl_prefix.depth, 1)
        self.change(1, 0)
        self.evaluate()
        self.assertEqual(self.stream._kl_prefix.depth, 3)
        # Exercise the capture budget without triggering a scratch file.
        old = self.stream._kl_prefix
        cut = type(old)(old.depth, old.key)
        states = NS(file=None, locations=dict(enumerate(old.values)), cache=self.stream.cache)
        self.stream.cache.ram_room = lambda: 1
        cut.capture(states, 1024)
        self.assertFalse(cut.values)


if __name__ == "__main__":
    unittest.main()
