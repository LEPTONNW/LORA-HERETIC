# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the full 411-matrix byte budget with CPU-only synthetic errors."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import os
from unittest.mock import patch
from unittest import TestCase

from heretic.quant_adjacent import neighborhoods
from heretic.quant_guard import PROJECTIONS
from heretic.quant_budget import check_wide_plan, wide_grid
from test_iq2_profiles import synthetic_allocator
from heretic.quant_budget import WIDE_ORDER, WIDE_PROFILES, check_iq2_plan
from heretic import quantization as q


def widen(solve):
    g = solve.__globals__
    g["RCO_STEPS"] = 1
    sizes = g["gguf"].GGML_QUANT_SIZES
    for k, size in zip(WIDE_ORDER, (50,56,66,74,82,84,98,110,136,144,272)):
        sizes.setdefault(k, (256, size))
        g["gguf"].GGMLQuantizationType[k] = k
    sys.modules["iq31"].types = [SimpleNamespace(name=k) for k in sizes]
    for i, row in enumerate(g["R"]):
        errors = [(.0001 if i % 9 == 0 else .1 + row["layer"] / 1000) *
                  (50 * block / (size*256)) ** 2 for block, size in sizes.values()]
        row["types"] = {k: dict(nmse=x, validation=x) for k,x in zip(sizes, errors)}
        row["train_batches"] = [[x, x*.9] for x in errors]
    # Q3_K is only encoded for the fixed head, not extrapolated from the scan.
    sizes["Q3_K"] = (256, 110)
    g["gguf"].GGMLQuantizationType["Q3_K"] = "Q3_K"
    return g["R"]


class WideBudgetTests(TestCase):
    @patch.dict(os.environ, {"HERETIC_GSQ_LEGACY_IQ": "1"})
    @patch.dict(os.environ, HERETIC_GSQ_UNIFIED="legacy")
    def test_all_profiles_with_a_low_risk_subset(self):
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            rows = widen(solve)
            self.assertFalse(wide_grid("Q4_K_M", rows))
            for profile in WIDE_PROFILES:
                with self.subTest(profile=profile):
                    target = q.TARGETS[profile]
                    plan = solve(profile, target)
                    self.assertTrue(q.current_plan(Path(tmp)/f"plan-{profile}.json", profile))
                    self.assertEqual(tuple(plan["iq_formats"]), WIDE_ORDER)
                    self.assertTrue(0 <= target - plan["payload_bpw"] < .001)
                    self.assertTrue({"IQ1_S", "IQ1_M"} & set(plan["counts"]))
                    self.assertEqual(sum(plan["elements"].values()), q.MATRIXSIZE)
                    floors = plan["projection_floors"]
                    for suffix in PROJECTIONS:
                        self.assertTrue(any(name.endswith(suffix) for name in floors))
                    self.assertEqual(set(floors.values()), {"IQ3_S"})
                    check_wide_plan(plan["plan"])
                    if profile == "IQ2_M":
                        self.assertEqual(len(check_iq2_plan(plan["plan"], wide=True)), 53)
                    bad = {**plan["plan"], rows[-1]["name"]: "Q4_K"}
                    with self.assertRaises(ValueError):
                        check_wide_plan(bad)

    @patch.dict(os.environ, {"HERETIC_GSQ_LEGACY_IQ": "1"})
    def test_grouped_rco_and_kl_grid(self):
        with TemporaryDirectory() as tmp, synthetic_allocator(Path(tmp)) as solve:
            rows = widen(solve)
            labels = {r["name"]: ("embedding" if r["layer"] == 60 else
                                  "mlp" if ".mlp." in r["name"] else "attention") for r in rows}
            search = dict(records=rows, groups=labels, steps=1, weights=[1.]*len(rows),
                          expired=lambda:True, round_no=0, projection_floors=None)
            out = solve("IQ2_S", 2.75, search=search)
            for stage in ("initial", "best", "development", "final"):
                self.assertEqual(out[stage]["bytes"], out["initial"]["bytes"])
                check_wide_plan(out[stage]["plan"])
            alts = neighborhoods(rows, out["best"]["plan"], set(search["projection_floors"]),
                                 "IQ2_S", labels=labels)
            for alt in alts:
                self.assertNotIn(rows[-1]["name"], alt)
                for key, fmt in alt.items():
                    self.assertEqual(abs(WIDE_ORDER.index(out["best"]["plan"][key]) -
                                         WIDE_ORDER.index(fmt)), 1)
            del rows[-1]["types"]["IQ1_M"]
            with self.assertRaises(ValueError):
                wide_grid("IQ2_S", rows)

    def test_sensitivity_and_joint_budgets_are_distinct(self):
        from heretic.quant_calibration import LAYOUTS, PUBLIC, SENSITIVITY, LENGTH
        counts = LAYOUTS[PUBLIC]
        self.assertEqual(sum(counts.values()) * LENGTH, 524288)
        self.assertEqual(sum(v//2 for v in counts.values()) * LENGTH, 262144)
        self.assertEqual(LAYOUTS[SENSITIVITY], {k:2*v for k,v in counts.items()})
        self.assertEqual(sum(LAYOUTS[SENSITIVITY].values()) * LENGTH, 1048576)
