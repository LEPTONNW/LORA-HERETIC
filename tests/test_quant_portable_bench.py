# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from heretic import quant_portable_bench as bench
from heretic import quant_bench_data as data


class Tiny:
    def __init__(self):
        self.head = "out"
        self.device = torch.device("cpu")
        self.w = torch.eye(4)
        self.store = SimpleNamespace(entries={"out": SimpleNamespace(shape=(4, 4),
                                      file=Path("model.safetensors"), dtype="F32")})
        self.blocks = [torch.nn.Identity(), torch.nn.Identity()]
        self.transform = self.lookup_transform = "old"

    def weight(self, key):
        return self.w if self.transform is None else self.transform(key, self.w)

    def forward(self, ids, attention_mask):
        x = self.w[ids]
        if self.lookup_transform:
            x = self.lookup_transform(x)
        for block in self.blocks:
            x = block(x)
        return x

    def project(self, hidden, *, weight):
        return hidden @ weight.t()


class BenchTests(TestCase):
    def test_held_out_separate_and_all_positions_scored(self):
        model = Tiny()
        sets = {}
        for i, key in enumerate(data.SPLITS):
            sets[key] = [
                dict(label="long", ids=[i] * 8195), dict(label="tools", ids=[1, 2, i, 3, 2], call=[1,4]),
                dict(label="en", ids=[3, i, 2])]
        hashes = dict(SELECTION="a", REPORT="b")
        with (patch.object(bench, "_prepare", return_value=(sets, hashes)),
              patch.object(data, "QUOTAS", dict(tools=5, long=8195, en=3)),
              patch.object(data, "BUDGET", 8203), patch.object(data, "LIMIT", 8195),
              patch("heretic.quant_sampling.host_room", return_value=0)):
            result = bench.evaluate(None, "tokenizer", model,
                                    lambda k, w: w[[2, 1, 0, 3]], lambda x: x*2, None)
        self.assertEqual(model.transform, "old")
        self.assertEqual(model.lookup_transform, "old")
        self.assertEqual(result["metrics"]["positions"], 8200)
        self.assertEqual(result["long_context_8192_plus"]["positions"], 3)
        self.assertEqual(result["tool_call_body"]["positions"], 2)
        self.assertEqual(result["selection"]["by_group"]["long"]["top1_matches"], 0)
        self.assertEqual(result["by_group"]["long"]["top1_matches"], 8194)
        self.assertEqual(result["metrics"]["vocabulary"], 4)
        self.assertEqual(result["token_ids_sha256"], "b")
        self.assertEqual(result["selection"]["token_ids_sha256"], "a")
        self.assertEqual(len(result["layers"]), 2)
        self.assertEqual(result["layers"][1]["hidden_state_nmse"], 1.0)
        self.assertFalse(model.blocks[0]._forward_hooks)
        json.dumps(result, allow_nan=False)

    def test_full_vocabulary_kl_direction(self):
        runtime = Tiny()
        x = torch.tensor([[0., 3., 2., 1.], [1., 3., 4., 4.]])
        y = x.flip(-1)
        kl, hits, _ = bench._score(runtime, x, y, None, None, 4)
        direct = (x.double().softmax(-1)*(x.double().log_softmax(-1)-y.double().log_softmax(-1))).sum(-1)
        torch.testing.assert_close(kl, direct, rtol=1e-5, atol=1e-6)
        self.assertFalse(hits.any())

    def test_template_and_compat_tokenizer_preserve_call(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        tok = Tokenizer(models.WordLevel({"[UNK]": 0, "plus": 1}, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"tokenizer-compat").mkdir()
            tok.save(str(root/"tokenizer-compat"/"tokenizer.json"))
            text = "{{ messages[0].content }} {{ messages[1].content }}"
            (root/"chat_template.jinja").write_text(text)
            render = bench.Renderer(root)
            self.assertEqual(render([dict(content="one"), dict(content="plus")]), [0, 1])
            tools = [dict(function=dict(name="plus", parameters={}), type="function")]
            messages = [dict(role="user", content="add"),
                        dict(role="assistant", content="", tool_calls=tools)]
            ids = render(messages, tools)
            self.assertEqual(ids.count(1), 2)
            a, b = render.call_span(ids)
            self.assertTrue(0 < a < b - 1 < len(ids)-1)
            self.assertEqual(ids[a+1:b].count(1), 1)

    def test_vocabulary_is_not_fixed_to_gemma(self):
        sets = {key:[dict(ids=[300000, i], group=key, label="en")] for i, key in enumerate(data.SPLITS)}
        with (patch.object(data, "BUDGET", 2), patch.object(data, "LIMIT", 2),
              patch.object(data, "QUOTAS", dict(en=2))):
            data.validate(sets, vocab_limit=300001)
            with self.assertRaises(ValueError):
                data.validate(sets)
