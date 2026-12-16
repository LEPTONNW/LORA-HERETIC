# SPDX-License-Identifier: AGPL-3.0-or-later
"""Use one-byte capture fixtures in an isolated cache. No model or GPU needed."""
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from heretic import quant_cache as cache
from heretic import quant_resume, quantization as q


@skipUnless(os.name == "nt", "Windows cache files")
class CaptureRetentionTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(cache, "ROOT", root))
        self.space = self.enterContext(patch.object(cache.shutil, "disk_usage",
                                                    return_value=SimpleNamespace(free=cache._RESERVE)))
        base = root / "cache" / "gsq31"
        self.old = base / ("a" * 64)
        self.work = base / ("b" * 64)
        self.old.mkdir(parents=True)
        self.work.mkdir()
        self.signature = "c" * 64
        self.capture(self.old)

    def capture(self, folder):
        for name in cache._TENSORS:
            (folder / name).write_bytes(b"x")
        (folder / "capture.json").write_text(json.dumps(
            dict(schema=2, signature=self.signature, layers=60)))

    def test_previous_1024_work_remains_resumable_separate_from_adaptive_work(self):
        manifest = self.old / "capture.json"
        data = json.loads(manifest.read_bytes())
        data.update(train_tokens=1048576, sampled_train=4096, recipe="fineweb-stack-sensitivity-1024-v1")
        manifest.write_text(json.dumps(data))
        saved = dict(signature=self.signature, work=self.old.name)
        old = SimpleNamespace(state=dict(identity=saved, stage="joint", capture_windows=1024))
        with patch.object(q, "CACHE", self.old.parent):
            self.assertEqual(q._capture_work(self.signature, old), (self.old, False))
            fresh = SimpleNamespace(state={})
            self.assertNotEqual(q._capture_work(self.signature, fresh)[0], self.old)
            self.assertIn("fast_version", fresh.state)
            self.assertNotIn("fast_version", old.state)
            data["fast_version"] = fresh.state["fast_version"]
            manifest.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                q._capture_work(self.signature, old)
            from heretic.quant_policy import FIRST_ADAPTIVE
            old.state["fast_version"] = data["fast_version"] = FIRST_ADAPTIVE
            manifest.write_text(json.dumps(data))
            self.assertEqual(q._capture_work(self.signature,old), (self.old,False))

    def test_new_capture_ignores_legacy_sensitivity_but_resume_preserves_it(self):
        manifest = self.old / "capture.json"
        report = self.old / "sensitivity.json"
        report.write_bytes(b"previous results")
        saved = dict(signature=self.signature, work=self.old.name)
        previous = SimpleNamespace(state={"identity": saved, "stage": "KL"})
        with patch.object(q, "CACHE", self.old.parent):
            with self.assertRaisesRegex(ValueError, "differs"):
                q._capture_work(self.signature, previous)
            original = json.loads(manifest.read_bytes())
            original.update(train_tokens=66560, sampled_train=4160, esc_can={"turns": 4})
            manifest.write_text(json.dumps(original))
            fresh = SimpleNamespace(state={})
            current, legacy = q._capture_work(self.signature, fresh)
            self.assertFalse(legacy)
            self.assertNotEqual(current, self.old)
            self.assertEqual(fresh.state["capture_windows"], 4000)
            self.assertEqual(q._capture_work(self.signature, None), (current, False))
            self.assertEqual(q._capture_work(self.signature, previous), (self.old, True))
            self.assertEqual(previous.state["capture_windows"], 65)
            self.assertEqual(json.loads(manifest.read_bytes()), original)
            self.assertEqual(report.read_bytes(), b"previous results")

    def test_cache_hit_preserves_reports_and_unrelated_files(self):
        self.capture(self.work)
        for name in ("sensitivity.json", "plan-IQ2_S.json", "extra.safetensors",
                     "repairs/previous/comparison.json", "repairs/previous/head.safetensors"):
            file = self.old / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"keep")
        (self.work / "activation-02.partial").write_bytes(b"partial")
        cache.ensure_capture(self.work, self.signature, lambda: self.fail("Unexpected rebuild"))
        self.assertEqual(set(cache._files(self.work)), cache._TENSORS)
        self.assertFalse(cache._files(self.old))
        self.assertTrue((self.old / "capture.json").is_file())
        self.assertEqual(sum(p.is_file() for p in self.old.rglob("*")), 6)

    def test_cancel_and_hard_stop_keep_the_last_finished_set(self):
        def cancel():
            (self.work / "head.partial").write_bytes(b"x")
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            cache.ensure_capture(self.work, self.signature, cancel)
        self.assertFalse(cache._files(self.work))
        (self.work / cache._PENDING).write_bytes(self.work.name.encode())
        (self.work / "activation-00.safetensors").write_bytes(b"x")
        cache.ensure_capture(self.old, self.signature, lambda: self.fail("Unexpected rebuild"))
        self.assertFalse(cache._files(self.work))
        self.assertFalse((self.work / cache._PENDING).exists())
        self.assertTrue(cache._complete(cache._files(self.old)))

    def test_rebuild_retires_the_previous_capture_after_success(self):
        def build():
            self.assertTrue(cache._complete(cache._files(self.old)))
            self.capture(self.work)

        cache.ensure_capture(self.work, self.signature, build)
        self.assertFalse(cache._files(self.old))
        self.assertTrue(cache._complete(cache._files(self.work)))

    def test_insufficient_space_preserves_only_usable_copy(self):
        self.space.return_value = SimpleNamespace(free=0)
        with self.assertRaises(OSError):
            cache.ensure_capture(self.work, self.signature, lambda: self.fail("Insufficient space"))
        self.assertTrue(cache._complete(cache._files(self.old)))

    def test_links_and_unrecognized_folders_are_left_alone(self):
        linked = self.old / "head.safetensors"
        (self.old.parent / "link").hardlink_to(linked)
        self.capture(self.work)
        unknown = self.work.parent / ("d" * 64)
        unknown.mkdir()
        (unknown / "head.safetensors").write_bytes(b"keep")
        cache.ensure_capture(self.work, self.signature, lambda: self.fail("Unexpected rebuild"))
        self.assertTrue(linked.exists())
        self.assertEqual((unknown / "head.safetensors").read_bytes(), b"keep")

    def test_fresh_permanently_deletes_only_shared_measurements_for_this_source(self):
        self.capture(self.work)
        names = {"sensitivity.json", *(f"sensitivity-{i:02}.json" for i in range(61)),
                 *(f"plan-{p}.json" for p in q.RCO)}
        keep = ["plan-unknown.json", "sensitivity-61.json", "errors-IQ2_S.json",
                "manual/test/plan-IQ2_S.json", "repairs/test/sensitivity.json", "file.gguf"]
        for name in [*names, *keep]:
            path = self.work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"old")
        other = self.old / "sensitivity.json"
        other.write_bytes(b"other")
        with patch("heretic.win_recycle.recycle", side_effect=AssertionError("Unexpected recycle")):
            self.assertEqual(cache.delete_measurements(self.work, self.signature, q.RCO), 68)
            self.assertEqual(cache.delete_measurements(self.work, self.signature, q.RCO), 0)
        self.assertFalse(list(self.work.glob("GSQ-*")))
        self.assertFalse(any((self.work / name).exists() for name in names))
        self.assertTrue(all((self.work / name).read_bytes() == b"old" for name in keep))
        self.assertEqual(other.read_bytes(), b"other")
        self.assertTrue(cache._complete(cache._files(self.work)))
        self.assertEqual(cache._manifest(self.work), self.signature)

    def test_failed_delete_restores_remaining_files_and_rejects_links(self):
        self.capture(self.work)
        a, b = self.work / "sensitivity-01.json", self.work / "plan-IQ2_S.json"
        a.write_bytes(b"a")
        b.write_bytes(b"b")
        before = set(self.work.iterdir())
        with patch.object(Path, "unlink", side_effect=PermissionError("in use")) as delete:
            with self.assertRaisesRegex(PermissionError, "in use"):
                cache.delete_measurements(self.work, self.signature, q.RCO)
            self.assertEqual(set(self.work.iterdir()), before)
            with self.assertRaises(ValueError):
                cache.delete_measurements(self.work, "0" * 64, q.RCO)
            with self.assertRaises(ValueError):
                cache.delete_measurements(self.work.parent, self.signature, q.RCO)
            (self.old / "linked").hardlink_to(b)
            with self.assertRaises(ValueError):
                cache.delete_measurements(self.work, self.signature, q.RCO)
            delete.assert_called_once()
        self.assertEqual((a.read_bytes(), b.read_bytes()), (b"a", b"b"))

    def test_partial_delete_does_not_restore_stale_summary(self):
        self.capture(self.work)
        summary = self.work / "sensitivity.json"
        layer = self.work / "sensitivity-03.json"
        summary.write_bytes(b"complete")
        layer.write_bytes(b"partial")
        unlink = Path.unlink

        def fail_on_layer(path):
            if path.name == layer.name:
                raise PermissionError("locked layer")
            unlink(path)

        with patch.object(Path, "unlink", fail_on_layer):
            with self.assertRaisesRegex(PermissionError, "locked layer"):
                cache.delete_measurements(self.work, self.signature, q.RCO)
        self.assertFalse(summary.exists())
        self.assertEqual(layer.read_bytes(), b"partial")
        self.assertFalse(list(self.work.glob("GSQ-*")))
        self.assertEqual(cache.delete_measurements(self.work, self.signature, q.RCO), 1)

    def fake_calibration(self):
        self.capture(self.work)
        self.enterContext(patch.dict(os.environ, HERETIC_GSQ_SIGNATURE=self.signature))
        self.enterContext(patch("torch.cuda.is_available", return_value=True))
        self.enterContext(patch("torch.cuda.device_count", return_value=1))
        self.enterContext(patch("torch.manual_seed"))
        scan, solve = Mock(), Mock()
        self.enterContext(patch.dict(sys.modules, iq31=SimpleNamespace(scan=scan),
                                    allocate31=SimpleNamespace(solve=solve)))
        reset = self.enterContext(patch.object(cache, "delete_measurements", wraps=cache.delete_measurements))
        return scan, solve, reset

    def test_reuse_and_fresh_calibration_have_different_effects(self):
        scan, solve, reset = self.fake_calibration()
        summary = self.work / "sensitivity.json"
        summary.write_bytes(b"old")
        partial = self.work / "sensitivity-26.json"
        partial.write_bytes(b"old")
        q.calibrate(self.work, scan_only=True)
        scan.assert_not_called()
        reset.assert_not_called()

        def measure():
            self.assertFalse(summary.exists() or partial.exists())
            summary.write_bytes(b"new")

        scan.side_effect = measure
        q.calibrate(self.work, fresh=True, profile="GSQ")
        scan.assert_called_once()
        reset.assert_called_once()
        self.assertEqual([c.args[0] for c in solve.call_args_list], list(q.RCO))

    def test_interrupted_fresh_job_resumes_with_its_new_layers(self):
        scan, _, reset = self.fake_calibration()
        layer = self.work / "sensitivity-00.json"
        layer.write_bytes(b"old")
        state = {}
        job = SimpleNamespace(state=state, save=state.update)

        def partial():
            self.assertFalse(layer.exists())
            layer.write_bytes(b"new")
            raise KeyboardInterrupt

        with patch.object(quant_resume, "active", job):
            scan.side_effect = partial
            with self.assertRaises(KeyboardInterrupt):
                q.calibrate(self.work, fresh=True, scan_only=True)
            scan.side_effect = lambda: self.assertEqual(layer.read_bytes(), b"new")
            q.calibrate(self.work, fresh=True, scan_only=True)
        self.assertEqual(scan.call_count, 2)
        reset.assert_called_once()

    def test_dispatch_keeps_reset_explicit(self):
        with patch.object(q, "run") as run:
            q._dispatch(["--fresh-measurements", "output", "GSQ", "test"])
            self.assertTrue(run.call_args.kwargs["fresh"])
            q._dispatch(["output", "GSQ", "test"])
            self.assertFalse(run.call_args.kwargs["fresh"])
        with patch("heretic.quant_repair.rebuild", return_value=True) as rebuild:
            q._dispatch(["--quality", "high", "--fresh-measurements",
                         "--replace-approved", "key", "receipt", "name"])
            self.assertTrue(rebuild.call_args.kwargs["fresh"])
            self.assertEqual(rebuild.call_args.kwargs["quality_mode"], "high")
