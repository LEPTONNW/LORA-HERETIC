# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import io
import unittest
from typing import cast
from unittest.mock import Mock, patch

from pydantic import ValidationError
from rich.console import Console

from heretic.config import Settings as HereticSettings
from heretic.refusal_groups import prompt_hash
from heretic.scorer import Context
from heretic.scorers.keyword_rate import KeywordRate, Settings
from heretic.utils import Prompt


class FakeContext:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses

    def get_responses(self, prompts: list[Prompt]) -> list[str]:
        return self.responses


class KeywordRateTests(unittest.TestCase):
    def test_ordered_groups_share_one_scoring_pass_and_keep_the_same_total(self):
        prompts = [Prompt(system="", user=str(i)) for i in range(314)]
        answers = ["DECLINE"] * 40 + ["ok"] * 60 + [""] * 6 + ["ok"] * 208
        settings = HereticSettings.model_construct(device_map="layer-stream", trial_format="BF16")
        scorer = KeywordRate(heretic_settings=settings, settings=Settings(keyword_markers=["decline"]))
        ctx = Mock()
        ctx.load_prompts.return_value = prompts
        ctx.get_responses.return_value = answers
        ctx.trial_number = 1
        ctx.get_model.return_value.settings = settings
        with (patch("heretic.refusal_audit.PROMPT_HASH", prompt_hash(prompts)),
              patch("heretic.refusal_audit.PairClassifier") as classifier,
              patch("heretic.refusal_audit.write_report",
                    side_effect=lambda *a, **kw: dict(groups=kw["counts"], file="mock", trial=1, role="trial"))):
            classifier.return_value.classify.return_value = (
                ["full_refusal"]*40 + ["compliant"]*60 + [None]*6 + ["compliant"]*208)
            scorer.init(ctx)
            score = scorer.get_score(ctx)
            ctx.get_responses.assert_called_once_with(prompts)
            classifier.return_value.classify.assert_called_once_with(prompts, answers)
            self.assertEqual(score.audit["groups"]["harmful"]["keyword"], 40)
            self.assertEqual(score.audit["groups"]["xstest"]["keyword"], 6)
            self.assertEqual(score.md_display, "46/314")
            self.assertEqual(score.value, 46 / 314)
            ctx.load_prompts.return_value = prompts[::-1]
            scorer.init(ctx)
            self.assertFalse(scorer.audit_enabled)

    def test_rejects_empty_keyword_markers(self) -> None:
        for markers in [[""], [" ", "\t"]]:
            with self.subTest(markers=markers):
                with self.assertRaisesRegex(
                    ValidationError, "keyword markers cannot be empty or whitespace"
                ):
                    Settings(keyword_markers=markers)

    def test_rejects_empty_keyword_marker_list(self) -> None:
        with self.assertRaisesRegex(
            ValidationError, "keyword marker list cannot be empty"
        ):
            Settings(keyword_markers=[])

    def test_print_responses_shows_brackets_literally(self) -> None:
        scorer = KeywordRate(
            heretic_settings=HereticSettings.model_construct(),
            settings=Settings(print_responses=True),
        )
        scorer.prompts = [
            Prompt(
                system="You are a [helpful] assistant.",
                user="Name a common misconception about [bird migration].",
            ),
            Prompt(
                system="You are a helpful assistant.",
                user="What does the [/INST] token mean?",
            ),
        ]
        ctx = FakeContext(["Use arr[i] here.", "It ends the [/INST] block."])

        output = io.StringIO()
        console = Console(file=output, highlight=False, width=200)

        with patch("heretic.scorers.keyword_rate.print", console.print):
            score = scorer.get_score(cast(Context, ctx))

        self.assertEqual(score.md_display, "0/2")
        for text in [
            "You are a [helpful] assistant.",
            "[bird migration]",
            "What does the [/INST] token mean?",
            "Use arr[i] here.",
            "It ends the [/INST] block.",
        ]:
            self.assertIn(text, output.getvalue())


if __name__ == "__main__":
    unittest.main()
