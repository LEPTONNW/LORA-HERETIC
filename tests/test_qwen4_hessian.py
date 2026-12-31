# SPDX-License-Identifier: AGPL-3.0-or-later
"""NVFP4 block search on synthetic Qwen4 experts, with no model or data files."""
import unittest
from unittest.mock import patch

import torch

from heretic import qwen4_hessian as h, qwen4_pack as pack


def reference(packed, scales, globals_):
    values = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=packed.device)
    codes = torch.empty((*packed.shape[:2], packed.shape[2] * 2), device=packed.device, dtype=torch.long)
    codes[..., ::2], codes[..., 1::2] = packed % 16, packed // 16
    x = values[codes % 8] * torch.where(codes >= 8, -1., 1.)
    return x * scales.float().repeat_interleave(16, -1) * globals_[:, None, None]


def output_sse(target, approx, inputs):
    # Compute the equivalent block outputs directly, independent of Gram and
    # the score reduction used by the optimizer.
    diff = (target.double() - approx.double()).unflatten(-1, (-1, 16))
    output = torch.einsum("erbk,etbk->erbt", diff, inputs.double().unflatten(-1, (-1, 16)))
    return output.square().sum(-1)


class HessianTests(unittest.TestCase):
    def test_low_nibble_first_ties_and_decode_gradient(self):
        row = [.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6.]
        weight = torch.tensor(row + [-x for x in row], dtype=torch.bfloat16).reshape(1, 1, 16)
        q, s, g = pack.pack(weight)
        rounded = h._round(weight.float())
        self.assertEqual(rounded[0, 0, :8].tolist(), [0, 2, 2, 4, 4, 6, 6, 7])
        self.assertTrue(torch.equal(q, rounded[..., ::2] | (rounded[..., 1::2] << 4)))
        decoded = h.unpack(q, s, g.requires_grad_())
        self.assertEqual(decoded.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(decoded, reference(q, s, g).bfloat16()))
        decoded[..., :8].sum().backward()
        self.assertGreater(float(g.grad[0]), 0)

    def test_gram_accumulates_even_with_empty_and_sliced_inputs(self):
        x = torch.randn(32, 4201, generator=torch.Generator().manual_seed(105)).bfloat16().T
        gram = torch.zeros(2, 16, 16)
        for token_rows in (x[:0], x[:4100], x[4100:]):
            h.accumulate_(gram, token_rows)
        for matrix, block in zip(gram, x.float().split(16, dim=-1), strict=True):
            torch.testing.assert_close(matrix, block.T @ block, rtol=5e-5, atol=5e-4)

    def test_no_observations_preserve_noncanonical_payload(self):
        # A second pass must start at the actual file, even if the scale
        # or codes were moved by an earlier optimization round.
        source = torch.ones(2, 3, 32, dtype=torch.bfloat16)
        q, s, g = pack.pack(source)
        q[0].fill_(128)
        s.view(torch.uint8)[1].zero_()
        data, scales = h.optimize(source, q, s, g, torch.zeros(2, 2, 16, 16))
        self.assertTrue(torch.equal(data, q))
        self.assertTrue(torch.equal(scales.view(torch.uint8), s.view(torch.uint8)))
        self.assertNotEqual(q.data_ptr(), data.data_ptr())
        self.assertNotEqual(s.data_ptr(), scales.data_ptr())

    def test_scale_follows_inputs_instead_of_weight_only_error(self):
        source = torch.zeros(1, 1, 16, dtype=torch.bfloat16)
        source[0, 0, :2] = torch.tensor([6., 1.21875])
        q, s, g = pack.pack(source)
        gram = torch.zeros(1, 1, 16, 16)
        gram[0, 0, 1, 1] = 1
        q2, s2 = h.optimize(source, q, s, g, gram)
        old = (source - h.unpack(q, s, g)).square()
        new = (source - h.unpack(q2, s2, g)).square()
        self.assertGreater(float(new.sum()), float(old.sum()))
        self.assertLess(float(new[0, 0, 1]), float(old[0, 0, 1]))
        self.assertFalse(torch.equal(q2, q))
        # Diagonal sensitivities alone miss the cancellation between channels.
        x = torch.zeros(16)
        x[:2] = torch.tensor([.4, 1.])
        diagonal = torch.diag(x.square())[None, None]
        full = torch.outer(x, x)[None, None]
        _, d = h.optimize(source, q, s, g, diagonal)
        correlated, c = h.optimize(source, q, s, g, full)
        self.assertEqual(float(d.item()), 448.)
        self.assertEqual(float(c.item()), 416.)
        self.assertLess(abs(float((source - h.unpack(correlated, c, g)).float().flatten() @ x)), .005)

    def _verify(self, device):
        rng = torch.Generator().manual_seed(125)
        weight = torch.randn(3, 8, 64, generator=rng).to(device, torch.bfloat16)
        inputs = torch.randn(3, 23, 64, generator=rng).to(device, torch.bfloat16)
        inputs[:, :, 0] = inputs[:, :, 1] * 2
        inputs[-1].zero_()
        gram = torch.zeros(3, 4, 16, 16, device=device)
        for hx, x in zip(gram, inputs, strict=True):
            h.accumulate_(hx, x)
        # Paged weights interleave gate and up, leaving a stride between experts.
        q, s, g = (x.to(device).repeat_interleave(2, 0)[::2] for x in pack.pack(weight))
        before = reference(q, s, g)
        with patch.object(h, "_SEARCH_BLOCKS", 12), patch.object(h, "_DECODE_BLOCKS", 12):
            q2, s2 = h.optimize(weight, q, s, g, gram)
            decoded = h.unpack(q2, s2, g)
        self.assertTrue(torch.equal(reference(q, s, g), before))
        after = reference(q2, s2, g)
        self.assertTrue(torch.equal(decoded, after.bfloat16()))
        self.assertTrue(torch.equal(q[-1], q2[-1]))
        self.assertTrue(torch.equal(s[-1].view(torch.uint8), s2[-1].view(torch.uint8)))
        for a, b in ((before, after), (before.bfloat16(), decoded)):
            old = output_sse(weight, a, inputs)
            new = output_sse(weight, b, inputs)
            self.assertTrue((new <= old + 1e-8).all())
            self.assertLess(float(new.sum()), float(old.sum()))
        return q2.cpu(), s2.view(torch.uint8).cpu()

    def test_per_block_output_error_and_chunk_boundaries(self):
        self._verify("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_and_cpu_same_packed_result(self):
        for cuda, cpu in zip(self._verify("cuda"), self._verify("cpu"), strict=True):
            self.assertTrue(torch.equal(cuda, cpu))

    def test_rejects_invalid_layout_and_non_finite_values(self):
        w = torch.ones(1, 1, 16, dtype=torch.bfloat16)
        q, s, g = pack.pack(w)
        gram = torch.eye(16)[None, None]
        with self.assertRaises(ValueError):
            h.accumulate_(gram[0], w[0, :, :-1])
        with self.assertRaises(ValueError):
            h.unpack(q, s.float(), g)
        for inputs in [(w, q, s, g * 0, gram), (w, q, s, g, gram[0]),
                       (w, q, s, g, gram * float("nan")), (w * float("inf"), q, s, g, gram)]:
            with self.assertRaises(ValueError):
                h.optimize(*inputs)
