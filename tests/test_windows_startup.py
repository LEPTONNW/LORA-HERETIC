# SPDX-License-Identifier: AGPL-3.0-or-later
"""Windows launcher checks without creating or starting a virtual environment."""
import base64
import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch

import prepare_windows as setup


class EditableInstallTests(unittest.TestCase):
    def setUp(self):
        root = Path(r"D:\모델양자화\LORA HERETIC")
        venv = root / ".venv"
        self.enterContext(patch.multiple(setup, ROOT=root, VENV=venv))
        self.packages = venv / "Lib" / "site-packages"
        self.link = self.packages / "heretic_llm.pth"
        self.record = self.packages / "heretic_llm-2.1.0.dist-info" / "RECORD"
        self.original = str(root / "src").encode("utf-8")
        self.files = {self.link: self.original, self.record: self.row(self.original)}
        self.enterContext(patch.object(Path, "is_file", lambda p: p in self.files))
        self.enterContext(patch.object(Path, "resolve", lambda p: p))
        self.enterContext(patch.object(Path, "glob", lambda p, pattern: [self.record]))
        self.enterContext(patch.object(Path, "read_bytes", lambda p: self.files[p]))
        self.enterContext(patch.object(Path, "write_bytes", lambda p, b: self.files.__setitem__(p, b)))

    @staticmethod
    def row(data):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        return f"heretic_llm.pth,sha256={digest},{len(data)}\r\n".encode()

    def test_repair_before_site_import_and_reuse_on_next_launch(self):
        setup._make_project_link_relative()
        expected = b"..\\..\\..\\src\n"
        self.assertEqual(self.files[self.link], expected)
        self.assertEqual(self.files[self.record], self.row(expected))
        with patch.object(Path, "write_bytes") as write:
            setup._make_project_link_relative()
            write.assert_not_called()

    def test_other_paths_and_custom_pth_code_are_preserved(self):
        for data in (b"D:\\Other\\src", self.original + b"\nimport custom\n"):
            self.files[self.link] = data
            with patch.object(Path, "write_bytes") as write:
                setup._make_project_link_relative()
                write.assert_not_called()
