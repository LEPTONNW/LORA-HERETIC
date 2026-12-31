# SPDX-License-Identifier: AGPL-3.0-or-later
"""Simulate low space, path retries, resume and catalog routing without any user weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from heretic import disk_guard, quant_resume, quant_storage, quantization as q


class OutputStorageTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.multiple(q, ROOT=self.root, MODEL=self.root/"models",
                                        OUTPUT=self.root/"output", QUANTIZATION=self.root/"quantization"))
        self.enterContext(patch.object(quant_resume, "HOME", self.root/"cache"/"jobs"))
        self.external = self.root/"선택한 경로"/"새 저장 폴더"
        self.name = "Trial-NVFP4-W4A8"
        self.args = ["--nvfp4-mode", "W4A8", "models", "NVFP4", self.name]
        self.requests = []
        self.answers = []

    def send(self, data):
        self.requests.append(data)
        disk_guard.reply(self.answers.pop(0))

    def bind(self, job):
        job.bind("models", "NVFP4", self.name, "sig", "tok", job.folder, "fixed", None)

    def test_retries_and_prebind_resume(self):
        full = self.root/"full"
        occupied = self.root/"occupied"
        occupied.mkdir()
        taken = occupied/("mmproj-"+self.name+".gguf")
        taken.write_bytes(b"original")
        self.answers = ["relative", str(full), str(occupied), f'"{self.external}"']
        def space(path):
            return (8 if path == self.external else 1) * 2**30
        with (patch.object(quant_storage, "_space", side_effect=space),
              disk_guard.watch(self.fail, self.send), self.assertRaises(KeyboardInterrupt),
              quant_resume.session(self.args)):
            job = quant_resume.active
            quant_storage.reserve(job, self.name, "NVFP4", 4*2**30, companions=(taken.name,))
            self.assertEqual(q.destination(self.name, "NVFP4").parent, self.external)
            self.bind(job)
            job.path("publish.part").write_bytes(b"safe")
            raise KeyboardInterrupt
        self.assertEqual([r["error"] for r in self.requests], ["", "absolute", "space", "exists"])
        self.assertEqual(taken.read_bytes(), b"original")
        self.assertFalse(full.exists())
        self.assertEqual(quant_resume.pending()[0]["output_dir"], str(self.external))
        with quant_resume.session(["--resume", job.key]):
            resumed = quant_resume.active
            self.bind(resumed)
            self.assertEqual(resumed.path("publish.part").read_bytes(), b"safe")
            self.assertEqual(q.destination(self.name, "NVFP4").parent, self.external)
        self.assertEqual(q.destination(self.name, "NVFP4").parent, q.QUANTIZATION/"NVFP4")

    def test_move_paused_job_and_reject_another_workspace(self):
        self.answers = [str(self.external)]
        with (disk_guard.watch(self.fail, self.send), patch.object(quant_storage, "_space",
              side_effect=[2**30, 6*2**30]), self.assertRaises(KeyboardInterrupt), quant_resume.session(self.args)):
            job = quant_resume.active
            self.bind(job)
            old = job.path("a.part")
            old.write_bytes(b"data")
            quant_storage.reserve(job, self.name, "NVFP4", 3*2**30)
            self.assertEqual(self.requests[-1]["bytes"], 3*2**30 + 4)
            self.assertEqual(job.path("a.part").read_bytes(), old.read_bytes())
            self.assertNotEqual(job.path("a.part"), old)
            raise KeyboardInterrupt
        (job.folder/".heretic-owner").write_bytes(b"0"*32)
        with self.assertRaises(ValueError):
            quant_resume.Job(job.key)

    def test_cancel_when_project_already_below_emergency_floor(self):
        self.answers = [None]
        with (patch.object(disk_guard.shutil, "disk_usage", return_value=SimpleNamespace(free=512*2**20)),
              self.assertRaises(SystemExit) as stopped,
              disk_guard.watch(self.fail, self.send, choosing_output=True), quant_resume.session(self.args)):
            quant_storage.reserve(quant_resume.active, self.name, "NVFP4", 4*2**30)
        self.assertEqual(stopped.exception.code, 130)
        self.assertEqual(self.requests[0]["kind"], "output")
        self.assertFalse(quant_resume.HOME.exists())
        self.assertFalse(q.QUANTIZATION.exists())

    def test_no_picker_keeps_noninteractive_error(self):
        with (patch.object(quant_storage, "_space", return_value=1), self.assertRaises(OSError),
              quant_resume.session(self.args)):
            quant_storage.reserve(quant_resume.active, self.name, "NVFP4", 2**33)
