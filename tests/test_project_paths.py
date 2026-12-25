# SPDX-License-Identifier: AGPL-3.0-or-later
"""Windows relocation checks. All journal lookups use a memory-only file list."""
import json
import os
import stat
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from heretic import project_paths as paths


class ModelReadinessTests(unittest.TestCase):
    def test_qwen4_uses_tiktoken_instead_of_tokenizer_json(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "config.json").write_bytes(b'{"model_type":"qwen4_moe"}')
            (folder / "model.safetensors").write_bytes(b"mock")
            for name in ("tiktoken.model", "encoding_qwen4.py", "tokenization_qwen4.py",
                         "tokenizer_config.json"):
                self.assertEqual(paths.missing_model_file(folder), name)
                (folder / name).write_bytes(b"mock")
            self.assertEqual(paths.missing_model_file(folder), "")

    def test_copying_original_weights_while_the_menu_is_open(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            self.assertEqual(paths.missing_model_file(folder), "config.json")
            (folder / "config.json").write_bytes(b"{}")
            self.assertEqual(paths.missing_model_file(folder), "tokenizer.json")
            (folder / "tokenizer.json").write_bytes(b"{}")
            index = folder / "model.safetensors.index.json"
            index.write_bytes(b"{")
            self.assertEqual(paths.missing_model_file(folder), index.name)
            index.write_text(json.dumps({"weight_map": {
                "x": "first.safetensors", "y": "second.safetensors"
            }}), encoding="utf-8")
            (folder / "first.safetensors").write_bytes(b"x")
            (folder / "second.safetensors").touch()
            self.assertEqual(paths.missing_model_file(folder), "second.safetensors")
            (folder / "second.safetensors").write_bytes(b"y")
            self.assertEqual(paths.missing_model_file(folder), "")

    def test_single_weight_file(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                (folder / name).write_bytes(b"data")
            self.assertEqual(paths.missing_model_file(folder), "")


class ExportFolderTests(unittest.TestCase):
    def test_only_the_default_output_accepts_an_empty_git_marker(self):
        output = paths.OUTPUT
        marker = output / ".gitkeep"
        info = SimpleNamespace(st_mode=stat.S_IFREG, st_size=0, st_file_attributes=0)
        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(Path, "is_dir", return_value=True),
            patch.object(Path, "iterdir", return_value=[marker]) as children,
            patch.object(Path, "lstat", return_value=info),
        ):
            self.assertFalse(paths.export_directory_in_use(output))
            info.st_size = 1
            self.assertTrue(paths.export_directory_in_use(output))
            info.st_size = 0
            info.st_file_attributes = stat.FILE_ATTRIBUTE_REPARSE_POINT
            self.assertTrue(paths.export_directory_in_use(output))
            info.st_file_attributes = 0
            children.return_value = [marker, output / "model.safetensors"]
            self.assertTrue(paths.export_directory_in_use(output))
            children.return_value = [output / "custom" / ".gitkeep"]
            self.assertTrue(paths.export_directory_in_use(output / "custom"))


@unittest.skipUnless(os.name == "nt", "Windows project paths")
class RelocatedProject(unittest.TestCase):
    def setUp(self):
        root = Path(r"R:\이동한 폴더 (테스트)\New Heretic")
        base = root / "checkpoints_layerwise"
        self.enterContext(patch.multiple(paths, ROOT=root, MODEL=root / "models",
                                         STAGED=base / "staged", CHECKPOINTS=base))
        self.old = r"T:\이전 폴더\Heretic\models"
        self.filename = "T----이전--폴더--Heretic--models.jsonl"
        self.files = {}
        self.enterContext(patch.object(Path, "glob", lambda folder, mask: (
            p for p in self.files if p.parent == folder and p.match(mask)
        )))
        self.enterContext(patch.object(Path, "is_file", lambda p: p in self.files))
        self.enterContext(patch.object(Path, "stat", lambda p, **kw: SimpleNamespace(
            st_size=self.files[p], st_file_attributes=0,
        )))

    def test_new_run_and_portable_settings(self):
        target = paths.STAGED / "models.jsonl"
        self.assertEqual(paths.active_journal(), target)
        self.files[target] = 30
        self.assertEqual(paths.staged_journal(), target)
        self.assertEqual(paths.checkpoint_model("models", paths.MODEL, target, "saved"), str(paths.MODEL))
        cfg = Mock()
        cfg.model_copy.return_value.model_dump_json.return_value = '{"model":"models"}'
        self.assertEqual(json.loads(paths.study_settings(cfg, True))["model"], "models")
        cfg.model_copy.assert_called_once_with(update={"model": "models"})

    def test_old_name_stays_in_place_after_move(self):
        staged = paths.STAGED / self.filename
        self.files[paths.CHECKPOINTS / self.filename] = 25
        self.files[staged] = 50
        self.files[paths.STAGED / "M----이전--폴더--Heretic--models.jsonl"] = 0
        self.assertEqual(paths.old_filename(self.old), self.filename)
        self.assertEqual(paths.active_journal(), staged)
        self.assertEqual(paths.checkpoint_model(self.old, paths.MODEL, staged, "saved"), str(paths.MODEL))
        self.assertEqual(paths.checkpoint_model("models", paths.MODEL, staged, "saved"), str(paths.MODEL))

    def test_named_backup_is_ignored_and_drive_root_record_is_valid(self):
        self.files[paths.STAGED / "backup--models.jsonl"] = 50
        self.assertEqual(paths.active_journal(), paths.STAGED / "models.jsonl")
        drive = paths.STAGED / paths.old_filename(r"F:\models")
        self.files[drive] = 40
        self.assertEqual(paths.active_journal(), drive)

    def test_empty_staged_and_previous_layout(self):
        legacy = paths.CHECKPOINTS / self.filename
        self.files[paths.STAGED / "models.jsonl"] = 0
        self.files[legacy] = 35
        self.assertEqual(paths.active_journal(), legacy)
        self.assertEqual(paths.staged_journal(), paths.STAGED / "models.jsonl")

    def test_ambiguity_and_mismatched_record_fail_closed(self):
        staged = paths.STAGED / self.filename
        self.files[staged] = 50
        self.files[paths.STAGED / "models.jsonl"] = 23
        with self.assertRaisesRegex(ValueError, "여러 개"):
            paths.active_journal()
        with self.assertRaises(ValueError):
            paths.checkpoint_model(self.old, paths.MODEL, staged, None)
        with self.assertRaises(ValueError):
            paths.checkpoint_model(r"T:\다른 프로젝트\models", paths.MODEL, staged, "saved")
        with self.assertRaises(ValueError):
            paths.checkpoint_model("../models", paths.MODEL, staged, "saved")

    def test_link_and_custom_model(self):
        staged = paths.STAGED / self.filename
        self.files[staged] = 50
        with patch.object(Path, "lstat", return_value=SimpleNamespace(
                st_size=50, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)):
            with self.assertRaisesRegex(ValueError, "연결된"):
                paths.staged_journal()
        self.assertEqual(paths.journal_path(paths.STAGED, "custom/name"),
                         paths.STAGED / "custom--name.jsonl")

    def test_relative_tool_override_uses_project_root(self):
        with patch.dict(os.environ, HERETIC_LLAMA_TOOLS="local tools"):
            self.assertEqual(paths.tools_directory(), paths.ROOT / "local tools")


if __name__ == "__main__":
    unittest.main()
