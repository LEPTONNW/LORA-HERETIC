# SPDX-License-Identifier: AGPL-3.0-or-later
import itertools
import json
from unittest import TestCase
from unittest.mock import patch

import torch

from heretic import quant_portable_rco as rco


def row(group, options):
    return dict(shape=[2, 3, 512], group=group,
                types={fmt: dict(bytes=b, loss=v, validation=v, nmse=v)
                       for fmt, (b, v) in options.items()})


class PortableRCOTests(TestCase):
    def test_exact_and_stable(self):
        rows = {
            "blk.0.attn_k.weight": row("attention", {"IQ2_S": (8, .2), "IQ3_S": (13, .01)}),
            "blk.2.attn_k.weight": row("attention", {"IQ2_S": (8, .09), "IQ3_S": (13, .07)}),
            "blk.0.ffn_down_exps.weight": row("mlp", {"IQ2_XS": (10, .8), "IQ3_S": (17, .02)}),
            "blk.1.ffn_down_exps.weight": row("mlp", {"IQ2_XS": (10, .3), "IQ3_S": (17, .2)}),
            "token_embd.weight": row("embedding", {"Q3_K": (20, .2), "Q8_0": (100, 0.)}),
        }
        before = torch.get_num_threads()
        plan, info = rco.allocate(rows, "IQ2_S", 68, "fast")
        self.assertEqual(info["steps"], 120)
        self.assertEqual(info["group_bytes"], {"attention": 21, "mlp": 27, "embedding": 20})
        self.assertEqual(plan["blk.0.attn_k.weight"], "IQ3_S")
        self.assertEqual(plan["blk.0.ffn_down_exps.weight"], "IQ3_S")
        self.assertLessEqual(info["best_proxy"], info["initial_proxy"])
        self.assertEqual(torch.get_num_threads(), before)
        self.assertEqual((plan, info), rco.allocate(dict(reversed(list(rows.items()))), "IQ2_S", 68, "fast"))
        json.dumps(info, allow_nan=False)

    def test_caps(self):
        rows = {"a": row("mlp", {"Q3_K": (9, .3), "Q4_K": (11, .2)}),
                "b": row("mlp", {"Q4_K": (9, .3), "Q6_K": (16, .2)})}
        for limit in (-15, 17, 18, 19, 21, 25, 27, 31):
            plan, info = rco.allocate(rows, "Q4_K_M", limit, "high_plus")
            spent = sum(rows[k]["types"][fmt]["bytes"] for k, fmt in plan.items())
            reachable = [a+b for a,b in itertools.product((9,11), (9,16)) if a+b <= limit]
            self.assertEqual(spent, max(reachable, default=18))
            self.assertEqual(info["overshoot_bytes"], max(18-limit, 0))

    def test_invalid_and_empty(self):
        self.assertEqual(rco.allocate({}, "IQ3_S", -7, "high")[1]["overshoot_bytes"], 7)
        for b, x in ((1, float("nan")), (1, -3), (0, .1)):
            with self.assertRaises(ValueError):
                rco.allocate({"k": row("other", {"Q8_0": (b,x)})}, "IQ3_XS", 500, "balanced")
        with self.assertRaises(ValueError):
            rco.allocate({"k": row("other", {"IQ2_S": (9, .3)})}, "Q4_K_M", 9, "fast")

    def test_large_irregular_grid(self):
        rows = {f"blk.{i}.w": row("other", {"IQ2_S": (91, .2), "IQ3_S": (100000007+i, .09)})
                for i in range(50)}
        with patch.object(rco, "_STEPS", {"high": 2}):
            plan, info = rco.allocate(rows, "IQ2_M", 1300010000, "high")
        self.assertEqual(info["seed"], "integer_dual")
        self.assertLessEqual(info["bytes"], info["budget_bytes"])
        self.assertEqual(list(plan.values()).count("IQ3_S"), 13)
        self.assertEqual(sum(info["group_bytes"].values()), info["bytes"])
