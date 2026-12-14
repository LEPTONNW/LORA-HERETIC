# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import unittest
from io import BytesIO
from unittest.mock import Mock

from heretic.refusal_groups import trial_counts
from heretic.tui_status import Snapshot


class RefusalHistoryTests(unittest.TestCase):
    def test_legacy_projection_preserves_all_possible_totals(self):
        for total in range(315):
            split = trial_counts({"md_display": f"{total}/314 (NVFP4)"}, 96)
            self.assertTrue(split["estimated"])
            self.assertEqual(split["harmful"] + split["xstest"], total)
            self.assertLessEqual(abs(split["harmful"] - total * 100 / 314), .5)
        self.assertEqual(trial_counts({"md_display": "46/314"}, 96),
                         dict(harmful=15, xstest=31, estimated=True))
        for value in ("46/100", "315/314", "NaN", "-1/314"):
            self.assertIsNone(trial_counts({"md_display": value}, 96))

    def test_measured_counts_and_original_objectives_survive_journal_read(self):
        audit = dict(role="trial", trial=96, groups={
            "harmful": dict(keyword=40, total=100), "xstest": dict(keyword=6, total=214)})
        for extra in (dict(audit=audit), dict(refusal_counts=dict(harmful=40, xstest=6))):
            scores = [dict(name="Refusals", score=dict(md_display="46/314", **extra),
                           baseline=dict(md_display="126/314")),
                      dict(name="KL divergence", score=dict(value=.069198))]
            rows = [dict(op_code=4, trial_id=0), dict(op_code=8, trial_id=0,
                    user_attr=dict(index=96, scores=scores)), dict(op_code=6, trial_id=0,
                    datetime_complete="2026-01-01T12:00:00", state=1)]
            path = Mock()
            path.open.return_value = BytesIO(b"".join(json.dumps(r).encode()+b"\n" for r in rows))
            snapshot = Snapshot.read(path)
            self.assertEqual(snapshot.scores, [(96, "46/314", .069198)])
            self.assertEqual(snapshot.details[96]["refusals"], dict(harmful=40,xstest=6,estimated=False))
        self.assertIsNone(trial_counts(dict(md_display="46/314",audit=audit), 97))
        self.assertIsNone(trial_counts(dict(md_display="45/314",audit=audit), 96))
        self.assertIsNone(trial_counts(dict(md_display="46/314",audit=dict(audit,role="review")), 96))
