# SPDX-License-Identifier: AGPL-3.0-or-later
import hashlib
import json
import os
import queue
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from heretic import quant_decision as decision, quant_resume as resume, quantization as q


class DecisionTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        for change in [patch.object(resume, "HOME", self.root/"pending"),
                       patch.object(q, "QUANTIZATION", self.root/"gguf"),
                       patch.object(q, "ROOT", self.root)]:
            change.start()
            self.addCleanup(change.stop)
        folder = self.root/"output"
        folder.mkdir()
        (folder/"config.json").write_text("{}")
        self.tok = q.tokenizer_hash(folder)
        self.args = ["--quality","high","output","IQ2_S","Test-HQ"]
        self.job = resume.Job("e"*32, self.args)
        self.job.bind("output","IQ2_S","Test-HQ","test",self.tok,self.root,"a",None)
        self.job.export_context = dict(profile="IQ2_S", quality_mode="high", model="gemma4-31b",
            signature="test", tokenizer=self.tok, source="output")
        self.data = b"GGUF" + bytes(range(40))
        self.tmp = self.job.path("publish.part")
        self.tmp.write_bytes(self.data)
        self.target = q.destination("Test-HQ","IQ2_S")
        self.target.parent.mkdir(parents=True)
        self.info = dict(self.job.export_context, quality=dict(metrics=dict(
            kl_divergence=.3349695, top1_matches=1169, positions=1344)), size=len(self.data),
            plan_selection=dict(selected="block_joint"), sha256=hashlib.sha256(self.data).hexdigest())
        self.previous = self.target.with_name("old.gguf")
        self.previous.write_bytes(b"unchanged")

    def test_failed_gates_and_explicit_separate(self):
        for key, value in (("same_bpw_comparison",dict(passed=False,separate=True)),
                           ("repair",dict(comparison=dict(meets_quality_gate=False)))):
            self.assertTrue(decision.needs_decision({key:value}))
        self.assertFalse(decision.needs_decision(dict(refinement=dict(passed=False))))
        self.assertFalse(decision.needs_decision(self.info))
        self.info["repair"]=dict(save_mode="replace",comparison=dict(meets_quality_gate=False,accepted=False))
        with patch.object(decision,"_ask",return_value="yes"):
            decision.final(self.job,self.info)
        saved=json.loads(self.target.with_suffix(".gguf.json").read_bytes())
        self.assertEqual(self.target.read_bytes(),self.data)
        self.assertEqual(saved["repair"]["save_mode"], "separate")
        self.assertFalse(saved["repair"]["comparison"]["accepted"])
        self.assertEqual(self.previous.read_bytes(),b"unchanged")

    def test_refinement_always_saves_one_final_pair_without_overwriting(self):
        self.job.state["identity"]["name"] = "Test-Refine32"
        original = self.target.with_name("Test-Refine32.gguf")
        original.write_bytes(b"existing model")
        original.with_suffix(".gguf.json").write_bytes(b"existing manifest")
        occupied = original.with_name("Test-2-Refine32.gguf.json")
        occupied.write_bytes(b"reserved")
        self.info.pop("plan_selection")
        self.info.update(quality_mode="refine32",refinement=dict(passed=False,selected="round-1-scale"))
        with patch.object(decision,"_ask",side_effect=AssertionError("automatic save")):
            decision.final(self.job,self.info)
        self.job.finish()
        candidate = original.with_name("Test-3-Refine32.gguf")
        self.assertEqual(candidate.read_bytes(),self.data)
        meta = json.loads(candidate.with_suffix(".gguf.json").read_bytes())
        self.assertEqual(meta["save_decision"],dict(choice="automatic",mode="separate",stage="round-1-scale"))
        self.assertFalse(meta["refinement"]["passed"])
        self.assertTrue(meta["refinement"]["published"])
        self.assertEqual(original.read_bytes(),b"existing model")
        self.assertEqual(original.with_suffix(".gguf.json").read_bytes(),b"existing manifest")
        self.assertEqual(occupied.read_bytes(),b"reserved")
        self.assertEqual(q.resolve_model(meta["id"])[0],candidate)

    def test_refinement_resume_after_rename_does_not_create_duplicate(self):
        self.job.state["identity"]["name"] = "Test-Refine"
        self.info.update(quality_mode="refine", refinement=dict(passed=True,selected="round-1-scale"))
        target = self.target.with_name("Test-Refine.gguf")
        with patch.object(decision,"_ask",side_effect=AssertionError("automatic save")):
            with patch.object(q,"_publish_manifest",side_effect=OSError("disk full")),self.assertRaises(OSError):
                decision.final(self.job,self.info)
            self.assertEqual(target.read_bytes(),self.data)
            paused=resume.Job(self.job.key)
            with self.assertRaises(RuntimeError):
                paused.finish()
            decision.resolve(paused)
            paused.finish()
        self.assertTrue(target.with_suffix(".gguf.json").is_file())
        self.assertFalse(target.with_name("Test-2-Refine.gguf").exists())
        self.assertEqual(self.previous.read_bytes(),b"unchanged")

    def test_defer_and_resume_no_inference(self):
        with patch.object(decision,"_ask",return_value="later"), self.assertRaises(SystemExit) as exit:
            decision.final(self.job,self.info)
        self.assertEqual(exit.exception.code,130)
        self.assertEqual(resume.pending()[0]["status"],decision.STAGE)
        self.assertTrue(resume.pending()[0]["save_only"])
        with self.assertRaises(RuntimeError):
            resume.Job(self.job.key).finish()
        self.assertEqual(self.tmp.read_bytes(), self.data)
        self.assertFalse(self.target.exists())
        with (patch.object(decision,"_ask",return_value="yes"),
              patch.object(q,"_dispatch",side_effect=AssertionError("must not recompute")),
              patch.object(q,"CACHE",self.root/"locks"),
              patch.object(q,"listen_for_cancel"),
              patch("sys.argv",["q","--resume",self.job.key])):
            q.main()
        self.assertEqual(self.target.read_bytes(),self.data)
        self.assertEqual(resume.pending(),[])

    def test_decline_only_after_explicit_no(self):
        with self.assertRaises(SystemExit), resume.session(["--resume",self.job.key]):
            raise SystemExit(3)
        self.assertEqual(self.tmp.read_bytes(),self.data)
        with (patch.object(decision,"_ask",return_value="no"),self.assertRaises(SystemExit),
              resume.session(["--resume",self.job.key])):
            decision.final(resume.active,self.info)
        self.assertEqual(self.tmp.stat().st_size,0)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.previous.read_bytes(),b"unchanged")

    def test_damaged_or_colliding_export_never_published(self):
        self.tmp.write_bytes(b"GGUF"+bytes(40))
        with patch.object(decision,"_ask",return_value="yes"),self.assertRaises(ValueError):
            decision.final(self.job,self.info)
        self.assertFalse(self.target.exists())
        self.tmp.write_bytes(self.data)
        self.target.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            decision.resolve(resume.Job(self.job.key))
        self.assertEqual(self.target.read_bytes(),b"original")
        self.assertEqual(self.tmp.read_bytes(),self.data)

    def test_interrupted_manifest_can_resume_without_asking_twice(self):
        with (patch.object(decision,"_ask",return_value="yes"),
              patch.object(q,"_publish_manifest",side_effect=OSError("disk full")),self.assertRaises(OSError)):
            decision.final(self.job,self.info)
        self.assertEqual(self.target.read_bytes(),self.data)
        with patch.object(decision,"_ask",side_effect=AssertionError()):
            decision.resolve(resume.Job(self.job.key))
        self.assertTrue(self.target.with_suffix(".gguf.json").is_file())

    def test_rejected_joint_and_scale_keep_original_winner(self):
        parent=self.job.path("a.part")
        parent.write_bytes(b"GGUF parent")
        self.job.state.update(slot="a")
        for stage, answer in (("actual_kl","no"),("block_joint","yes"),("scale_kl","yes")):
            with self.job.path("b.part").open("w+b") as f:
                f.write(self.data)
                offer=decision.stage_offer(self.job,stage,f,self.info,self.info["quality"],[])
            with patch.object(decision,"_ask",return_value="later"),self.assertRaises(SystemExit):
                decision.commit_stage(self.job,"publish",offer,joint_finished=True)
            self.job=resume.Job(self.job.key)
            self.job.export_context=self.info.copy()
            self.assertTrue(self.job.state["joint_finished"])
            self.assertFalse(resume.pending()[0]["save_only"])
            self.assertEqual(self.job.path("b.part").read_bytes(),self.data)
            with patch.object(decision,"_ask",return_value=answer):
                decision.resolve(self.job)
            target=q.destination("Test-"+stage+"-HQ","IQ2_S")
            self.assertEqual(target.exists(),answer=="yes")
            self.assertEqual(parent.read_bytes(),b"GGUF parent")
            if target.exists():
                self.assertEqual(target.read_bytes(),self.data)
                self.assertEqual(json.loads(target.with_suffix(".gguf.json").read_bytes())
                                 ["plan_selection"]["selected"],stage)

    def test_windows_pipe_handles_unicode_and_explicit_yes(self):
        import subprocess
        import sys
        if sys.platform != "win32":
            self.skipTest("Windows PeekNamedPipe")
        code = """
from threading import Thread
from heretic.quantization import listen_for_cancel
from heretic.quant_decision import _ask,disconnected
def worker():
    try: listen_for_cancel()
    finally: disconnected()
Thread(target=worker,daemon=True).start()
print(_ask(dict(id="a"*32, name="한글-HQ", stage="block_joint", terminal=True,
                result=dict(quality=dict(metrics=dict(kl_divergence=.33,top1_matches=1169,positions=1344))))))
"""
        env = dict(os.environ,HERETIC_INK_SAVE="1",HERETIC_INK_DISK="1",PYTHONUTF8="1")
        with subprocess.Popen([sys.executable,"-u","-B","-c",code],stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding="utf8",env=env) as child:
            try:
                out, errors = child.communicate("save-answer "+"a"*32+" yes\n", timeout=12)
            finally:
                if child.poll() is None:
                    child.kill()
        self.assertEqual(child.returncode,0,errors)
        self.assertEqual(json.loads(out.splitlines()[0].split(" ",1)[1])["output"],"한글-HQ")
        self.assertEqual(out.splitlines()[-1],"yes")

    def test_disconnected_worker_and_late_answer(self):
        with (patch.dict(os.environ,HERETIC_INK_SAVE="1"),
              patch.object(decision,"_replies",queue.Queue())):
            decision.receive("save-answer stale no")
            decision.disconnected()
            with self.assertRaises(SystemExit) as exit:
                decision.final(self.job,self.info)
            self.assertEqual(exit.exception.code,130)
            self.assertEqual(self.tmp.read_bytes(),self.data)
