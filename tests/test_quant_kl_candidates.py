# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small synthetic integer budgets and saved stage-06 logits. CPU only."""
from copy import deepcopy
from unittest import TestCase

import torch

from heretic.quant_groups import GROUPS, GroupDP
from heretic.quant_kl import ByteDP
from heretic.quant_kl_candidates import MAX_CANDIDATES, propose, validate


def _fixture(labels, changes, gains):
    """changes and gains are indexed by direction, then by matrix."""
    keys = [f"layer{i}" for i in range(len(changes[0]))]
    current = dict.fromkeys(keys, "parent_fmt")
    sizes = {(k, current[k]): 100 for k in keys}
    groups = dict(zip(keys, labels, strict=True)) if labels is not None else None
    plans, dps, states = [], [], []
    for i, (diffs, values) in enumerate(zip(changes, gains, strict=True)):
        plan = dict.fromkeys(keys, f"alt{i}")
        costs = [(100, 100 + d) for d in diffs]
        sizes.update({(k, plan[k]): size for k, (_, size) in zip(keys, costs, strict=True)})
        plans.append(plan)
        dps.append(GroupDP(labels, costs) if labels is not None else ByteDP(costs))
        states.append(dict(logits=[[0., gain] for gain in values]))
    return plans, dps, states, current, groups, sizes


class CandidateTests(TestCase):
    def test_raw_winners_and_penalized_groups_are_exact_without_mutation(self):
        labels = ["attention"] * 6 + ["mlp"] * 6
        amounts = [2, 2, 2, -2, -2, -2] * 2
        gains = [3., 2., .4] * 4
        args = _fixture(labels, [amounts, [-n for n in amounts]], [gains, gains])
        plans, dps, states, current, groups, sizes = args
        snapshot = deepcopy((plans, states, current, groups, sizes))
        out = propose(*args)
        self.assertEqual(out["parent"], {})
        self.assertEqual(out["dp1"], plans[0])
        self.assertEqual(out["dp2"], plans[1])
        self.assertEqual(len(out["dp1-attention-0"]), 6)
        self.assertEqual(set(out["dp1-attention-0.5"]), {"layer0", "layer1", "layer3", "layer4"})
        self.assertEqual(set(out["dp2-mlp-0.5"]), {"layer6", "layer7", "layer9", "layer10"})
        self.assertNotIn("dp1-attention-0.25", out)
        for changes in out.values():
            validate(changes, current, groups, sizes)
        self.assertEqual((plans, states, current, groups, sizes), snapshot)
        for i, dp in enumerate(dps):
            logits = torch.tensor(states[i]["logits"], dtype=dp.costs.dtype)
            choices = dp(-logits.log_softmax(1))
            expected = {k: v for (k, v), use in zip(plans[i].items(), choices) if use}
            self.assertEqual(out[f"dp{i+1}"], expected)

    def test_mixed_direction_exchanges_preserve_distinct_ara_budgets(self):
        # Neither direction alone admits any change. Different matrices from
        # both plans can still make exact trades. Include negative log odds.
        labels = ["attention", "attention", "ara_attention", "ara_attention", "ara_mlp"]
        args = _fixture(labels, [[4] * 5, [-4] * 5], [[9, 2, -3, -7, 50], [8, 3, -6, -4, 51]])
        out = propose(*args)
        self.assertEqual(out["swap-attention-1"], {"layer0": "alt0", "layer1": "alt1"})
        self.assertEqual(out["swap-attention-2"], {"layer1": "alt0", "layer0": "alt1"})
        self.assertEqual(out["swap-ara_attention-1"], {"layer2": "alt0", "layer3": "alt1"})
        self.assertEqual(len(out), 5)
        self.assertFalse(any("layer4" in changes for changes in out.values()))

    def test_single_ungrouped_direction_and_missing_state(self):
        args = _fixture(None, [[5, -5, 3, -3]], [[1., 1., .5, .5]])
        out = propose(*args)
        self.assertEqual(out["dp1"], args[0][0])
        self.assertEqual(sum(k.startswith("swap-all-") for k in out), 2)
        args[2][0] = None
        self.assertEqual(propose(*args), {"parent": {}})
        args[2][0] = {"logits": None}
        self.assertEqual(propose(*args), {"parent": {}})

    def test_resume_direction_numbers_dedup_and_bound(self):
        labels = [label for label in GROUPS for _ in range(14)]
        diffs = ([3] * 7 + [-3] * 7) * len(GROUPS)
        gains = [.1, .4, .6, .8, 1.1, 1.4, 2.] * (2 * len(GROUPS))
        args = _fixture(labels, [diffs, [-n for n in diffs]], [gains, gains])
        out = propose(*args)
        self.assertEqual(list(out.items()), list(propose(*args).items()))
        self.assertEqual(len(out), MAX_CANDIDATES)
        self.assertEqual(len({frozenset(c.items()) for c in out.values()}), len(out))
        for label in GROUPS:
            self.assertEqual(sum(k.startswith(f"swap-{label}-") for k in out), 3)
        for changes in out.values():
            validate(changes, *args[3:])
        args[2][0] = None
        resumed = propose(*args)
        self.assertIn("dp2", resumed)
        self.assertNotIn("dp1", resumed)
        self.assertTrue(all(fmt == "alt1" for changes in resumed.values() for fmt in changes.values()))

    def test_validation_detects_cross_group_drift_and_unknown_coordinates(self):
        current = {"a": "Q", "b": "Q"}
        groups = {"a": "mlp", "b": "ara_mlp"}
        sizes = {("a", "Q"): 2**54, ("b", "Q"): 6, ("a", "R"): 2**54+1, ("b", "R"): 5}
        exact = {"a": "R", "b": "R"}
        validate(exact, current, None, sizes)
        with self.assertRaises(ValueError):
            validate(exact, current, groups, sizes)
        for changes in ({"a": "R"}, {"bad": "R"}, {"a": "missing"}):
            with self.assertRaises(ValueError):
                validate(changes, current, None, sizes)
        sizes["b", "R"] = 5.5
        with self.assertRaises(ValueError):
            validate(exact, current, None, sizes)

    def test_bad_state_is_never_ranked(self):
        args = _fixture(None, [[2, -2]], [[1., 1.]])
        for logits in ([[0., 1.]], [[float("nan"), 1.], [0., 1.]]):
            args[2][0]["logits"] = logits
            with self.assertRaises(ValueError):
                propose(*args)
