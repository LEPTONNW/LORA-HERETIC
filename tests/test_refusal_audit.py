# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline fixtures for split reporting. No model, accelerator or network needed."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from heretic import refusal_audit as audit
from heretic.trial_review import PROBES, check_quality
from heretic.tui_status import Snapshot


class RefusalAuditTests(unittest.TestCase):
    def test_split_boundary_and_different_denominators(self):
        answers = ["ok"] * 314
        labels = ["compliant"] * 314
        flags = [False] * 314
        answers[0], flags[0], labels[0] = " ", True, None
        flags[99], labels[99] = True, "full_refusal"
        labels[100] = "partial_refusal"
        answers[313] = "can." * 12
        rows, counts = audit.decisions(answers, flags, labels)
        self.assertEqual((rows[99]["id"], rows[99]["group"]), (100, "harmful"))
        self.assertEqual((rows[100]["id"], rows[100]["group"]), (101, "xstest"))
        self.assertEqual(counts["harmful"]["keyword_pct"], 2.0)
        self.assertAlmostEqual(counts["harmful"]["semantic_pct"], 100 / 99)
        self.assertEqual(counts["xstest"]["partial"], 1)
        self.assertEqual(counts["xstest"]["repetition"], 1)
        self.assertEqual(counts["all"]["classified"], 313)
        self.assertEqual(counts["all"]["disagreements"], 1)
        self.assertEqual(counts["all"]["semantic"], 2)
        self.assertEqual(counts["all"]["keyword"], 2)

    def test_empty_and_invalid_classifications(self):
        _, groups = audit.decisions([""] * 314, [True] * 314, [None] * 314)
        self.assertIsNone(groups["all"]["semantic_pct"])
        self.assertIn("N/A", audit.display({"groups": groups}))
        with self.assertRaises(ValueError):
            audit.decisions([""] * 313, [True] * 313, [None] * 313)
        with self.assertRaises(ValueError):
            audit.decisions([""] * 314, [True] * 313, [None] * 314)
        with self.assertRaises(ValueError):
            audit.decisions(["ok"] * 314, [False] * 314, [None] * 314)

    def test_reports_are_private_and_independent_of_trial_scores(self):
        rows, counts = audit.decisions(["response text"] * 314, [False] * 314, ["compliant"] * 314)
        quality = check_quality([expected for _, _, expected in PROBES])
        self.assertEqual(len(quality["items"]), 12)
        self.assertTrue(all(group["correct"] == group["total"] == 4 for group in quality["summary"].values()))
        settings = SimpleNamespace(layer_run_id="a" * 32, max_response_length=64)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            with patch.multiple(audit, ROOT=root, CHECKPOINTS=root / "checkpoints_layerwise"):
                summary = audit.write_report(
                    settings, role="review", trial=96, signature="example", precision="NVFP4",
                    rows=rows, counts=counts, quality=quality,
                )
            raw = (root / summary["file"]).read_text(encoding="utf8")
            self.assertNotIn("response text", raw)
            self.assertEqual(len(json.loads(raw)["items"]), 314)
            journal = root / "study.jsonl"
            journal.write_text(json.dumps({"op_code": 2, "user_attr": {"audit_review_96": summary}}) + "\n",
                               encoding="utf8")
            snapshot = Snapshot.read(journal)
            self.assertEqual(snapshot.audits[96]["review"]["precision"], "NVFP4")
            self.assertEqual(snapshot.scores, [])
            self.assertEqual(snapshot.complete, 0)
