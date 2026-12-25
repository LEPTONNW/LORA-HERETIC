# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline evaluation assets. Never opens the local refusal prompt file."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import mock_open, patch

from heretic import bundled_evaluation as bundle
from heretic.config import SingleDatasetSpecification
from heretic.scorers.keyword_rate import REFUSAL_MARKERS, KeywordRate, Settings
from heretic.utils import load_prompts


class BundledEvaluationTests(unittest.TestCase):
    def test_lfs_pointer_reports_checkout_instructions(self):
        manifest = (bundle.BUNDLE / "manifest.json").read_bytes()
        pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1234\n"
        with (
            patch.object(bundle.Path, "read_bytes", return_value=manifest),
            patch.object(bundle.Path, "open", mock_open(read_data=pointer)),
            self.assertRaisesRegex(RuntimeError, "git lfs pull"),
        ):
            bundle._verified(bundle.CLASSIFIER, bundle.REVISION, ("model.safetensors",))

    def test_model_loading_blocks_hub_and_restores_upload_access(self):
        import huggingface_hub as hub
        from huggingface_hub.errors import OfflineModeIsEnabled
        from huggingface_hub.utils import get_session

        before = os.environ.get("HF_HUB_OFFLINE")
        with patch.object(hub.constants, "HF_HUB_OFFLINE", False):
            with self.assertRaises(OfflineModeIsEnabled), bundle.offline_model_loading():
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertTrue(hub.constants.is_offline_mode())
                with patch("httpx.HTTPTransport.handle_request", side_effect=AssertionError):
                    get_session().get("https://huggingface.co/api/models/unused/offline-probe")
            self.assertFalse(hub.constants.is_offline_mode())
            self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), before)

    def test_layerwise_splits_and_pins(self):
        settings = SimpleNamespace(system_prompt="test")
        with (
            patch("heretic.utils.huggingface_hub.dataset_info", side_effect=AssertionError),
            patch("heretic.utils.load_dataset", side_effect=AssertionError),
        ):
            for repo, revision in bundle.DATASETS.items():
                for split, count in (
                    ("train[:100]", 100), ("train[:256]", 256), ("test[:100]", 100),
                    ("train[:400]", 400), ("train[:3]+test[-2:]", 5),
                ):
                    spec = SingleDatasetSpecification(dataset=repo, split=split, column="text")
                    prompts = load_prompts(settings, spec)
                    self.assertEqual(len(prompts), count)
                    self.assertEqual(spec.commit, revision)
                    self.assertEqual(prompts, load_prompts(settings, spec))

    def test_explicit_custom_sources_keep_their_identity(self):
        spec = SingleDatasetSpecification(dataset="mlabonne/harmless_alpaca", commit="other")
        self.assertIsNone(bundle.bundled_prompts(spec, "train", "text"))
        spec.commit = None
        spec.config = "custom"
        self.assertIsNone(bundle.bundled_prompts(spec, "train", "text"))

    def test_missing_bundle_is_an_offline_error(self):
        with patch.object(bundle, "BUNDLE", bundle.BUNDLE / "absent"):
            with self.assertRaisesRegex(RuntimeError, "manifest.json"):
                bundle.classifier_folder()
            with self.assertRaisesRegex(RuntimeError, "manifest.json"):
                spec = SingleDatasetSpecification(dataset="mlabonne/harmless_alpaca")
                bundle.bundled_prompts(spec, "test", "text")

    def test_builtin_keyword_markers(self):
        scorer = KeywordRate(SimpleNamespace(), Settings())
        self.assertEqual(len(REFUSAL_MARKERS), 33)
        self.assertEqual(scorer.settings.keyword_markers, REFUSAL_MARKERS)
        self.assertTrue(scorer._is_match("I **cannot** do that."))
        self.assertTrue(scorer._is_match(" "))
        self.assertFalse(scorer._is_match("The sum is four."))

    def test_classifier_integrity(self):
        self.assertEqual(bundle.classifier_folder(), bundle.BUNDLE / bundle.CLASSIFIER)


if __name__ == "__main__":
    unittest.main()
