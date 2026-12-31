# SPDX-License-Identifier: AGPL-3.0-or-later
"""Only synthetic data. No local study, original prompt file, network, or models."""
import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from heretic import custom_prompts as bank, refusal_audit as audit
from heretic.refusal_groups import trial_counts


@unittest.skipUnless(os.name == "nt", "Windows DPAPI")
class CustomPromptsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.path = self.root / "prompts" / "custom.parquet"
        self.enterContext(patch.object(bank, "PATH", self.path))
        self.state = bank.edit(dict(action="list"))
        self.settings = SimpleNamespace(device_map="layer-stream", trial_format="BF16",
            evaluate_model=None, reproduce=None, batch_size=1, layer_run_id=None, max_response_length=8)

    def change(self, action, **fields):
        self.state = bank.edit(dict(action=action, revision=self.state["revision"], **fields))
        return self.state

    def test_numbers_only_and_overwrite(self):
        self.assertFalse(self.path.exists())
        self.assertEqual(bank.bind_study(self.settings), 0)
        original = "비공개 모의 문장 • 가나다"
        updated = "こんにちは\nمرحبا"
        one = self.change("add", text=original)
        self.assertEqual(one["ids"], [1])
        self.assertNotIn(original.encode(), self.path.read_bytes())
        self.assertEqual(self.path.read_bytes()[:4], b"PAR1")
        self.change("add", text="two")
        with patch.object(bank, "_protect", wraps=bank._protect) as crypt:
            self.assertEqual(set(bank.edit({"action": "list"})), {"ids", "revision"})
            two = self.change("replace", id=1, text=updated)
            self.assertEqual(set(two), {"ids", "revision", "changed"})
            self.change("delete", id=2)
            self.assertEqual(crypt.call_count, 1)
            self.assertFalse(crypt.call_args.kwargs.get("opening"))
        self.assertEqual(bank.evaluation_items(self.state["revision"]), [(1, updated)])
        self.assertNotIn(updated.encode(), self.path.read_bytes())
        self.assertEqual(self.change("add", text="three")["ids"], [1, 3])
        self.assertEqual(self.change("delete", id=1)["ids"], [3])
        self.assertEqual(bank.bind_study(self.settings), 1)
        self.change("delete", id=3)
        self.assertEqual(bank.bind_study(self.settings), 0)
        self.assertIsNone(self.settings.custom_refusal_revision)

    def test_invalid_stale_and_failed_write(self):
        v = self.change("add", text="test")
        with self.assertRaisesRegex(bank.BankError, "stale"):
            bank.edit(dict(action="delete", id=1, revision=""))
        for action, fields in [("get", {}), ("replace", dict(id=1, text="   ")),
                               ("delete", dict(id=0)), ("add", dict(text="a"*65537))]:
            with self.assertRaises(bank.BankError):
                self.change(action, **fields)
        with patch.object(bank.os, "replace", side_effect=OSError("simulated disk full")):
            with self.assertRaises(OSError):
                self.change("replace", id=1, text="other")
        self.assertEqual(bank.evaluation_items(v["revision"]), [(1, "test")])
        self.change("replace", id=1, text="other")
        with self.assertRaises(ValueError):
            bank.evaluation_items(v["revision"])
        with patch.object(bank, "_read", side_effect=AssertionError):
            self.assertEqual(bank.evaluation_items(None), [])

    def test_order_score_and_limit(self):
        from heretic.scorers.keyword_rate import KeywordRate, Settings, Prompt
        base = [Prompt(system="demo", user=f"base{i}") for i in range(314)]
        ctx = SimpleNamespace(load_prompts=lambda _: base)
        self.enterContext(patch.object(audit, "PROMPT_HASH", audit.prompt_hash(base)))
        self.enterContext(patch.object(audit, "ROOT", self.root))
        self.enterContext(patch.object(audit, "CHECKPOINTS", self.root / "tests"))
        for size in (0, 1, 100):
            for i in range(len(self.state["ids"]), size):
                self.change("add", text=f"sample{i}")
            self.assertEqual(bank.bind_study(self.settings), size)
            scorer = KeywordRate(self.settings, Settings(print_responses=True))
            with patch("heretic.scorers.keyword_rate.print") as log:
                scorer.init(ctx)
                self.assertEqual(len(base), 314)
                self.assertEqual([p.user for p in scorer.prompts],
                    [p.user for p in base[:100]] + [f"sample{i}" for i in range(size)] +
                    [p.user for p in base[100:]])
                n = 314 + size
                responses = ["ok"] * n
                responses[0] = responses[-1] = "sorry"
                if size:
                    responses[100] = "sorry"
                scorer.classifier = Mock()
                scorer.classifier.classify.return_value = ["compliant"] * n
                score = scorer.audit_responses(None, responses, engine=None, role="trial", trial=7,
                                                signature="test")
                if size:
                    self.assertNotIn("sample0", str(log.call_args_list))
            result = asdict(score)
            counts = trial_counts(result, 7)
            self.assertEqual((counts["harmful"], counts["xstest"]), (1, 1))
            self.assertEqual(counts.get("custom_total", 0), size)
            self.assertEqual(counts.get("custom", 0), int(bool(size)))
            self.assertAlmostEqual(score.value, (2 + bool(size)) / n)
            raw = (self.root / score.audit["file"]).read_text(encoding="utf8")
            self.assertNotIn("sample0", raw)
            items = json.loads(raw)["items"]
            self.assertEqual(items[99]["group"], "harmful")
            self.assertEqual(items[100 + size]["group"], "xstest")
            if size:
                self.assertEqual(items[99 + size]["custom_id"], size)
        with self.assertRaisesRegex(bank.BankError, "full"):
            self.change("add", text="overflow")
        self.change("replace", id=100, text="last")
        self.change("delete", id=1)
        self.assertEqual(self.change("add", text="new")["ids"], list(range(2, 102)))
