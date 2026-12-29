# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise Windows file-sharing semantics with synthetic journals only."""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from heretic import tui_status
from heretic.study_lock import acquire_marker, marker_busy


@unittest.skipUnless(os.name == "nt", "Windows study leases")
class StudyLockTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="heretic-study-")))
        self.journal = self.root / "models.jsonl"
        self.journal.write_bytes(b'{"op_code":4}\n')
        self.marker = self.root / "models.jsonl.active"
        for key in ("ROOT", "CHECKPOINTS", "STAGED"):
            self.enterContext(patch.object(tui_status, key, self.root))

    def test_power_loss_marker_read_only_then_resume(self):
        self.marker.touch()
        self.assertFalse(tui_status.in_use())
        self.assertTrue(self.marker.exists())
        self.assertFalse(list(self.root.glob("*.lock-backup")))
        fd = acquire_marker(self.journal)
        try:
            self.assertTrue(tui_status.in_use())
            with self.assertRaises(FileExistsError):
                acquire_marker(self.journal)
        finally:
            os.close(fd)
        self.assertFalse(self.marker.exists())
        self.assertFalse(tui_status.in_use())
        self.assertEqual(len(list(self.root.glob("*.lock-backup"))), 1)
        self.assertEqual(self.journal.read_bytes(), b'{"op_code":4}\n')

    def test_legacy_live_owner_in_separate_process(self):
        code = ("import os,sys;fd=os.open(sys.argv[1],os.O_CREAT|os.O_EXCL|os.O_TEMPORARY|os.O_RDWR);"
                "print('ready',flush=True);sys.stdin.readline();os.close(fd)")
        with subprocess.Popen([sys.executable, "-B", "-c", code, str(self.marker)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
            try:
                self.assertEqual(child.stdout.readline().strip(), "ready")
                self.assertTrue(marker_busy(self.marker))
                with self.assertRaises(FileExistsError):
                    acquire_marker(self.journal)
                self.assertFalse(list(self.root.glob("*.lock-backup")))
            finally:
                child.communicate("\n", timeout=10)
        self.assertFalse(marker_busy(self.marker))

    def test_unknown_file_or_hardlink_is_never_claimed(self):
        self.marker.write_bytes(b"not an app lock")
        self.assertTrue(tui_status.in_use())
        with self.assertRaises(FileExistsError):
            acquire_marker(self.journal)
        self.assertEqual(self.marker.read_bytes(), b"not an app lock")
        other = self.root / "other.jsonl"
        source = self.root / "unrelated"
        source.touch()
        link = self.root / "other.jsonl.active"
        os.link(source, link)
        self.assertTrue(marker_busy(link))
        with self.assertRaises(FileExistsError):
            acquire_marker(other)
        self.assertTrue(link.samefile(source))

    def test_temporary_quantized_model_still_blocks_resume(self):
        self.marker.touch()
        (self.root / ".heretic-trial-mock.gguf").touch()
        self.assertTrue(tui_status.in_use())
