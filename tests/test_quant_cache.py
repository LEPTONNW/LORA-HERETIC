# SPDX-License-Identifier: AGPL-3.0-or-later
"""Use one-byte capture fixtures in an isolated cache. No model or GPU needed."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from heretic import quant_cache as cache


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
