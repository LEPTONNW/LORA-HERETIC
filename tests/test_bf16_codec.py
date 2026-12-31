# SPDX-License-Identifier: AGPL-3.0-or-later
"""No checkpoints, datasets, network, or model required."""
import os
import unittest
from unittest.mock import patch

import torch

from heretic import bf16_codec as codec


def samples():
    bits = torch.full((512, 512), -16622, dtype=torch.int16)
    bits[::4] = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(128, -1)
    return bits.view(torch.bfloat16)


class CodecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not codec.enabled() or not codec._native():
            raise unittest.SkipTest("BF16 host compiler unavailable")

    def test_all_patterns_and_chunks(self):
        x = samples()
        original = x.view(torch.int16).clone()
        with patch.object(codec, "_TILE", 32768):
            item = codec.pack_host(x)
        self.assertIsInstance(item, codec.Packed)
        self.assertLess(item.nbytes, x.nbytes)
        self.assertEqual(item.raw_nbytes, x.nbytes)
        self.assertEqual(len(item.spans), 8)
        x.zero_()
        out = torch.empty_like(x).flatten()
        for offset, piece in item.chunks():
            codec.restore_into(piece, out[offset:offset+piece.numel()])
        self.assertTrue(torch.equal(out.view(torch.int16), original.flatten()))
        self.assertTrue(torch.equal(codec.cpu_view(item).view(torch.int16), original))
        with self.assertRaises(ValueError):
            codec.restore_into(item, out[:-1])

    def test_unprofitable_unsupported_and_off(self):
        x = samples()
        entropy = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        for value in (entropy, x.T, x.float(), x[:1], x.flatten()[:-1], x.clone().requires_grad_()):
            self.assertIs(codec.pack_host(value), value)
        with patch.dict(os.environ, HERETIC_BF16_CACHE="0"):
            self.assertIs(codec.pack_host(x), x)
        with patch.object(codec, "_encode", side_effect=MemoryError):
            self.assertIs(codec.pack_host(x), x)

    def test_large_matrix_and_special_tile_boundary(self):
        x = torch.randn(4097, 1024, generator=torch.Generator().manual_seed(320)).bfloat16()
        item = codec.pack_host(x)
        self.assertEqual(len(item.spans), 2)
        self.assertTrue(torch.equal(item.to("cpu").view(torch.int16), x.view(torch.int16)))
        x.fill_(0)
        self.assertTrue(torch.equal(codec.pack_host(x).to("cpu").view(torch.int16), x.view(torch.int16)))

    @unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
    def test_cuda_stream_tile_and_pinned_ring(self):
        from heretic.quant_pipeline import Transfers
        device = torch.device("cuda:0")
        src = samples()
        item = codec.pack_host(src)
        with torch.cuda.device(device):
            self.assertIsNotNone(codec._decoder(device))
            torch.cuda.synchronize()
            with Transfers(device, 1, tile=8*1024**2) as pipe:
                results = []
                with torch.cuda.stream(pipe.copy):
                    for i in range(5):
                        x = torch.randn(4097, 1024, generator=torch.Generator().manual_seed(i)).bfloat16()
                        x[:256] = src.reshape(256, 1024)
                        y = pipe.upload_packed(codec.pack_host(x))
                        results.append((x, y))
                pipe.copy.synchronize()
                for x, y in results:
                    self.assertTrue(torch.equal(x.view(torch.int16), y.cpu().view(torch.int16)))
                with patch.dict(codec._DECODERS, {0: None}):
                    self.assertTrue(torch.equal(item.to(device).cpu().view(torch.int16), src.view(torch.int16)))
