# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU checks with synthetic K/V. No model files, prompts, GPU or server required."""
import unittest

import torch
from transformers import Gemma4TextConfig

from heretic.trial_chat_kv import PackedChatCache, pack, restore


class BF16ChatKV(unittest.TestCase):
    def test_incremental_storage(self):
        cfg = Gemma4TextConfig(num_hidden_layers=3, sliding_window=8,
                               layer_types=["full_attention", "sliding_attention", "full_attention"])
        for mode, row_bytes, max_error in (("Q8", 272, .0002), ("NVFP4", 148, .02)):
            with self.subTest(mode=mode):
                cache = PackedChatCache(cfg, mode)
                rng = torch.Generator().manual_seed(109)
                x = torch.randn(1, 50, 2, 256, dtype=torch.bfloat16, generator=rng).transpose(1, 2)
                x[:, :, 0] = 0
                for i in (0, 1):
                    for start, end in ((0, 31), (31, 48), (48, 49), (49, 50)):
                        new = x[..., start:end, :]
                        keys, values = cache.update(new, -new, i)
                        self.assertEqual(cache.get_seq_length(i), end)
                        expected = x[..., max(0, start - 7) if i else 0:end, :]
                        self.assertEqual(keys.shape, expected.shape)
                        self.assertEqual(keys.dtype, x.dtype)
                        torch.testing.assert_close(keys[..., start-end:, :], new, rtol=0, atol=0)
                        torch.testing.assert_close(keys, -values, rtol=0, atol=0)
                        self.assertLess((keys.float()-expected.float()).square().mean().item(), max_error)
                        layer = cache.layers[i]
                        self.assertEqual(layer.keys.dtype, torch.uint8)
                        self.assertEqual(layer.keys.shape, (1, 2, 7 if i else end, row_bytes))
                        self.assertEqual(layer.values.shape, layer.keys.shape)
                        if not i and start:
                            self.assertTrue(torch.equal(before, layer.keys[..., :start, :]))
                        before = layer.keys.clone()

    def test_nvfp4_codes_and_scales(self):
        # Positive/negative E2M1 levels including negative sign bits, low nibble first.
        x = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.])
        for d in (32, 64, 96, 256, 512):
            rows = x.repeat(d//16).expand(1, 2, 5, d).bfloat16()
            blob = pack(rows, "NVFP4")
            self.assertEqual(blob[0, 0, 0, :8].tolist(), [16,50,84,118,144,186,220,254])
            torch.testing.assert_close(restore(blob, "NVFP4", rows[:, :, -1:]), rows, rtol=0, atol=0)

    def test_reject_invalid_mode(self):
        with self.assertRaises(ValueError):
            pack(torch.zeros(1, 2, 7, 256), "Q4")
