# SPDX-License-Identifier: AGPL-3.0-or-later
import io
import json
from pathlib import Path
import struct
from unittest import TestCase
from unittest.mock import MagicMock, patch

from heretic import ink_status, quant_repair as repair, quantization as q


class PortableCatalogTests(TestCase):
    def test_size_uses_tensor_dimensions_and_fixed_external_tables(self):
        records = {
            "model.layers.0.weight": dict(shape=[256, 1024]),
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": dict(shape=[4096,128]),
            "model.visual.weight": dict(shape=[32,1024]),
        }
        header = json.dumps(records).encode()
        source = Path.cwd() / "mock-source" / "model.safetensors"
        with patch.object(Path, "open", return_value=io.BytesIO(struct.pack("<Q",len(header))+header)):
            slope, fixed = ink_status._payload_estimate(source, "sample")
        self.assertEqual(slope, 256*1024/8/2**30)
        self.assertEqual(fixed, 4096*128*34/32/2**30)

    def test_catalog_marks_archives_and_missing_or_measured_kl(self):
        item = dict(profile="IQ2_S", source="output/model", portable=True, hereticArchive=True)
        quality = dict(metrics={"kl_divergence":.13, "top1_agreement_pct":75},
                       layers=[{"hidden_state_nmse":.1},{"hidden_state_nmse":.2}])
        with patch.object(ink_status, "models", return_value=[
            (item.copy(), None, dict(quality=None)), (item.copy(), None, dict(quality=quality))
        ]):
            empty, scored = ink_status._catalog()
        self.assertTrue(empty["noKL"])
        self.assertTrue(empty["hereticArchive"])
        self.assertFalse(scored["noKL"])
        self.assertAlmostEqual(scored["lastScores"]["nmse"], .15)

    def test_nvfp4_catalog_separates_report_and_alpaca_first_token_metrics(self):
        item = dict(profile="NVFP4", source="models", portable=True, servingOnly=True,
                    nvfp4Refinable=True, nvfp4_mode="W4A16")
        alpaca = dict(dataset="mlabonne/harmless_alpaca", split="test[:100]", positions=100,
                      top1_matches=85, kl_divergence=.11)
        quality = dict(metrics={"kl_divergence":.22, "top1_agreement_pct":78},
                       layers=[{"hidden_state_nmse":.1},{"hidden_state_nmse":.2}],
                       harmless_alpaca=alpaca)
        with patch.object(ink_status, "models", return_value=[
            (item.copy(), None, {}),
            (item.copy(), None, dict(quality=quality)),
            (item.copy(), None, dict(quality=dict(quality, harmless_alpaca=dict(alpaca, positions=80)))),
        ]):
            initial, scored, partial = ink_status._catalog()
        self.assertNotIn("lastScores", initial)
        self.assertNotIn("lastAlpaca", initial)
        self.assertEqual(scored["lastAlpaca"], {"kl":.11, "matches":85})
        self.assertEqual(scored["layerNmse"], [.1,.2])
        self.assertAlmostEqual(scored["lastScores"]["nmse"], .15)
        self.assertEqual(scored["lastScores"]["kl"], .22)
        self.assertEqual(scored["lastScores"]["top1"], 78)
        self.assertNotIn("lastAlpaca", partial)

    def test_unscored_repair_only_publishes_separate_portable_file(self):
        old, side, new = MagicMock(), MagicMock(), MagicMock()
        old.stem = "input"
        prior = dict(profile="IQ3_S", source="models", pipeline="portable-gsq-v1",
                     quality_mode="fast", quality=None)
        result = dict(prior, target_bpw=3.5, manual_bpw=False, id="out",
                      repair=dict(save_mode="separate", previous_id="in"))
        with (patch.object(repair, "_approved_pair", return_value=(old,side,prior)),
              patch.object(repair, "_idle"), patch.object(repair, "_dispose_pair") as dispose,
              patch.object(q, "destination", return_value=new),
              patch.object(q, "resolve_model", return_value=(new,result)),
              patch.object(q, "run", return_value=result) as run):
            self.assertTrue(repair.rebuild("in","receipt","Out",save_mode="replace"))
            self.assertEqual(run.call_args.kwargs["save_mode"], "separate")
            result["quality"] = dict(metrics={"kl_divergence":float("nan")})
            with self.assertRaises(ValueError):
                repair.rebuild("in","receipt","Out",save_mode="separate")
            result["quality"] = None
            prior["quality"] = dict(metrics={"kl_divergence":.1})
            result["repair"]["save_mode"] = "replace"
            with self.assertRaises(ValueError):
                repair.rebuild("in","receipt","Out",save_mode="replace")
            result["repair"]["save_mode"] = "separate"
            result.pop("pipeline")
            with self.assertRaises(ValueError):
                repair.rebuild("in","receipt","Out",save_mode="separate")
            dispose.assert_not_called()
