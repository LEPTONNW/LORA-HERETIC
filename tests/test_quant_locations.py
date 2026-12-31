# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small synthetic output registry, without model files or a running server."""
import json
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from heretic import quant_locations as locations, quantization as q


class LocationTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.quant = self.root / "Heretic" / "quantization"
        self.enterContext(patch.object(q, "QUANTIZATION", self.quant))
        self.index = self.quant / ".locations"
        self.folder = self.root / "내 결과" / "보존 1"
        self.folder.mkdir(parents=True)
        self.model = self.folder / "샘플-NVFP4-W4A16.gguf"

    def pair(self, path):
        path.write_bytes(b"gguf")
        path.with_suffix(".gguf.json").write_bytes(b"{}")

    def test_only_final_indexed_pairs(self):
        self.assertEqual(list(locations.entries()), [])
        self.assertFalse(self.quant.exists())
        locations.register(self.model, "NVFP4")
        self.assertEqual(list(self.folder.iterdir()), [])
        self.assertEqual(list(locations.entries()), [])
        self.model.write_bytes(b"gguf")
        self.assertEqual(list(locations.entries()), [])
        self.pair(self.folder / "unrelated.gguf")
        self.model.with_suffix(".gguf.json").write_bytes(b"{}")
        locations.register(self.model, "NVFP4")
        self.assertEqual(len(list(self.index.iterdir())), 1)
        self.assertEqual(list(locations.entries()), [("NVFP4", self.model)])

    def test_same_names_are_independent_and_missing_drives_are_ignored(self):
        second = self.root / "Heretic" / "additional" / self.model.name
        second.parent.mkdir(parents=True)
        for model in (self.model, second):
            self.pair(model)
            locations.register(model, "NVFP4")
        self.assertCountEqual(list(locations.entries()), [("NVFP4", m) for m in (self.model, second)])
        self.folder.rename(self.folder.with_name("offline"))
        self.assertEqual(list(locations.entries()), [("NVFP4", second)])

    def test_bad_index_records_and_hardlinks_do_not_hide_valid_entries(self):
        self.pair(self.model)
        locations.register(self.model, "NVFP4")
        (self.index / ("0" * 64 + ".json")).write_bytes(b"{")
        (self.index / ("1" * 64 + ".json")).write_bytes(b"[]")
        foreign = self.folder / "foreign.gguf"
        self.pair(foreign)
        (self.index / ("2" * 64 + ".json")).write_text(
            json.dumps(dict(profile="NVFP4", path=str(foreign))), encoding="utf-8")
        self.assertEqual(list(locations.entries()), [("NVFP4", self.model)])
        alias = self.folder / "other.gguf"
        alias.hardlink_to(self.model)
        self.assertEqual(list(locations.entries()), [])
        with self.assertRaises(ValueError):
            locations.register(alias, "NVFP4")

    def test_validates_before_creating_anything(self):
        path = self.folder / "새 폴더" / "하위"
        self.assertEqual(locations.validate_folder(path), path)
        self.assertFalse(path.exists())
        for candidate in (
            self.quant, self.quant / "Q4", Path("relative"), Path("D:relative"),
            Path(r"\\?\D:\results"), Path(r"\\.\PhysicalDrive0"),
            Path(r"\\example.invalid\share"), self.folder / ".." / "other",
            self.folder / "NUL" / "dir", self.folder / "COM1.txt",
            self.folder / "file:stream", self.folder / "test.", self.folder / "bad?",
        ):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                locations.validate_folder(candidate)
        with self.assertRaises(FileNotFoundError):
            locations.register(path / self.model.name, "NVFP4")
        for name, profile in (("text.md", "NVFP4"), ("file.gguf", "unknown"),
                              ("illegal?.gguf", "NVFP4")):
            with self.subTest(name=name), self.assertRaises(ValueError):
                locations.register(self.folder / name, profile)
        self.assertFalse(self.quant.exists())

    def test_reparse_points_in_ancestors_and_index_are_rejected(self):
        self.pair(self.model)
        locations.register(self.model, "NVFP4")
        original = Path.lstat
        for junction in (self.folder.parent, self.index, self.model.with_suffix(".gguf.json")):
            def fake_lstat(path):
                if path == junction:
                    return SimpleNamespace(st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                                           st_mode=stat.S_IFDIR, st_nlink=1)
                return original(path)

            with self.subTest(junction=junction), patch.object(Path, "lstat", fake_lstat):
                self.assertEqual(list(locations.entries()), [])
                with self.assertRaises(ValueError):
                    locations.register(self.model, "NVFP4")
