# SPDX-License-Identifier: AGPL-3.0-or-later
"""No capacity is consumed beyond the small fixtures in the test directory."""
import errno
import json
import os
import queue
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from heretic import disk_guard as guard, quant_resume as qr, quant_plus_state as pause


class DiskTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.object(qr,"HOME",self.root/"resume"))
        self.dest = self.root / ("Heretic-checkpoint-"+"b"*32)
        self.dest.mkdir()
        self.requests = []
        self.alerts = []
        self.space = SimpleNamespace(free=4*guard.FLOOR)
        self.enterContext(patch.object(guard.shutil,"disk_usage",return_value=self.space))

    def request(self, data):
        self.requests.append(data)
        guard.reply(str(self.dest))

    def test_guard_limit_and_no_further_work(self):
        self.space.free = guard.FLOOR
        with self.assertRaises(SystemExit) as exit,guard.watch(self.alerts.append):
            self.fail("low space should prevent startup")
        self.assertEqual(exit.exception.code,75)
        self.assertEqual(self.alerts,[guard.ROOT.anchor])
        self.space.free += 1
        with guard.watch(self.alerts.append):
            guard.check()
        with self.assertRaises(SystemExit),guard.watch(self.alerts.append),guard.checkpoint_room(2):
            self.fail("the snapshot needs more space")

    def test_external_lion_and_reconnect(self):
        args = ["--quality","high_plus","--gsq-percent","5","models","IQ2_S","test"]
        groups = [{"a":torch.arange(5)}]
        with (patch.object(guard,"_destination",side_effect=[ValueError("drive"),self.dest]),
              self.assertRaises(SystemExit) as exit,guard.watch(self.alerts.append,self.request),
              qr.session(args)):
            job = qr.active
            job.bind("models","IQ2_S","test","sig","tok",self.root,"alg",None)
            self.space.free = guard.FLOOR
            pause.save(job,0,7,groups,None)
        self.assertEqual(exit.exception.code,75)
        self.assertEqual([r["error"] for r in self.requests],["","drive"])
        self.assertEqual(qr.pending()[0]["gsq_percent"],5)
        self.space.free = guard.FLOOR*3
        groups[0]["a"].zero_()
        with qr.session(["--resume",job.key]):
            saved,_ = pause.restore(qr.active,0,groups,{})
            self.assertEqual(saved["step"],7)
            self.assertEqual(groups[0]["a"].tolist(),list(range(5)))
            path = self.dest/"lion0.bin"
            path.write_bytes(b"x"*path.stat().st_size)
            with self.assertRaisesRegex(ValueError,"checksum"):
                pause.restore(qr.active,0,groups,{})
        self.assertFalse(qr.pending())

    def test_resume_fast_and_measurement_after_low_space(self):
        for args,quality in ((["models","IQ2_S","test"],"fast"),
                             (["--measure-quality","high","--fresh-measurements","models","GSQ","test"],"high")):
            with (patch.object(guard,"_destination",return_value=self.dest),
                  self.assertRaises(SystemExit),guard.watch(self.alerts.append,self.request),
                  qr.session(args)):
                job = qr.active
                job.bind("models",args[-2],"test","sig","tok",self.root,"algo",None)
                job.save("accepted",measurements_reset=True)
                job.state["stage"]="unfinished"
                raise OSError(errno.ENOSPC,"no space")
            self.assertEqual(qr.pending()[0]["quality"],quality)
            self.assertEqual(self.requests[-1]["kind"],"last")
            self.assertEqual(json.loads((self.dest/"state.json").read_bytes())["stage"],"accepted")
            with qr.session(["--resume",job.key]) as command:
                self.assertEqual(command,args)
                self.assertTrue(qr.active.state["measurements_reset"])
            (self.dest/"state.json").rename(self.dest/(quality+".json"))

    def test_cancel_does_not_overwrite_previous_state(self):
        with (self.assertRaises(SystemExit),guard.watch(self.alerts.append,lambda _:guard.reply(None)),
              qr.session(["models","IQ2_S","test"])):
            job = qr.active
            job.bind("models","IQ2_S","test","sig","tok",self.root,"alg",None)
            job.save("saved")
            self.space.free = guard.FLOOR
            guard.save_payload(job,job.path("scale0.bin"),50,lambda _: self.fail("cancelled"))
        self.assertEqual(qr.Job(job.key).state["stage"],"saved")

    def test_reject_relative_path_and_same_drive(self):
        for p in ("","..",r"folder","D:temp",str(self.root)):
            with self.assertRaises(ValueError):
                guard._destination(p,self.root.anchor,100)

    def test_fast_selection_replays_only_uncommitted_candidate(self):
        from heretic import quantization as q, quant_selection as selection, quant_report
        root = self.root
        def layout(fmt):
            return dict(plan={"weight":fmt}, bytes=8, rco_steps=1)
        (root/"plan-IQ2_S.json").write_text(json.dumps(dict(layout("A"),alternative=layout("B"))))
        (root/"capture.json").write_text("{}")
        labels = []
        def encode(file,profile,name,*,plan,**kwargs):
            file.write(plan["plan"]["weight"].encode())
            return dict(plan=plan["plan"],types={},actual_bpw=2.75,target_bpw=2.75)
        def evaluate(file,*,label,reference):
            labels.append(label)
            if len(labels) == 2:
                raise KeyboardInterrupt
            metrics = dict(positions=100,top1_matches=80,top1_agreement_pct=80.,
                           kl_divergence=0.12 if label=="balanced" else .15,
                           vocabulary=262144,kl_direction="source || gguf",unit="nats")
            return dict(selection=dict(metrics=metrics,token_ids_sha256="dev"),
                        layers=[dict(selection_hidden_state_nmse=.02)])
        def run():
            return selection.choose(root/"tmp","IQ2_S","test",root,quality_mode="fast")
        stubs = dict(dense31=SimpleNamespace(work=root), export31=SimpleNamespace(write_candidate=encode),
                     quality_data31=SimpleNamespace(GSQ_STEPS=32,REFIT_STEPS=48))
        with (patch.dict(sys.modules,stubs),patch.object(quant_report,"quality_report",evaluate),
              patch.object(q,"current_plan",return_value=True),patch.object(selection,"_publish_bytes"),
              patch("heretic.quant_policy.aligned",return_value=False)):
            with self.assertRaises(KeyboardInterrupt),qr.session(["models","IQ2_S","test"]):
                job = qr.active
                job.state["fast_save"] = True
                job.bind("models","IQ2_S","test","sig","tok",root,"alg",None)
                run()
            with qr.session(["--resume",job.key]):
                result = run()
            self.assertEqual(labels,["balanced","development","development"])
            self.assertEqual(result["plan"],{"weight":"A"})

    def test_safe_tensor_slot_saved_elsewhere_and_loaded_read_only(self):
        from safetensors.torch import load_file
        job = SimpleNamespace(state={})
        slot = self.root/"stream1.bin"
        data = {"teacher":torch.arange(4)}
        with (patch.object(guard,"_destination",return_value=self.dest),
              self.assertRaises(SystemExit),guard.watch(self.alerts.append,self.request)):
            self.space.free = guard.FLOOR
            guard.save_tensors(job, slot, data)
        self.assertFalse(slot.exists())
        saved = guard.payload(job, slot)
        self.assertTrue(torch.equal(load_file(str(saved))["teacher"],data["teacher"]))
        self.assertEqual(saved,self.dest/slot.name)

    def test_durable_journal_copied_when_trial_stops(self):
        journal = self.root/"study.jsonl"
        journal.write_text("previous trials")
        with (patch.object(guard,"_destination",return_value=self.dest),
              self.assertRaises(SystemExit),guard.watch(self.alerts.append,self.request)):
            guard.journal(journal)
            self.space.free = guard.FLOOR
            guard.check()
        self.assertEqual(journal.read_bytes(),(self.dest/journal.name).read_bytes())

    def test_guard_hands_off_to_pause_boundary(self):
        with self.assertRaises(KeyboardInterrupt),pause.pausable(True),patch.object(guard._thread,"interrupt_main") as interrupt:
            monitor = guard.Monitor(self.alerts.append)
            monitor.signal(self.root,asynchronous=True)
            self.assertTrue(pause.requested())
            interrupt.assert_not_called()

    def test_path_reply_through_ink_worker_pipes(self):
        from heretic import quantization as q, tui_bridge
        folder = "M:\\임시 저장소\\"+"가나다"*24
        rd,wr = os.pipe()
        with (os.fdopen(rd,"rb",buffering=0) as pipe, os.fdopen(wr,"wb",buffering=0) as sender,
              patch.object(sys,"stdin",pipe),patch.object(guard,"_replies",queue.Queue()),
              patch.object(tui_bridge,"_answers",queue.Queue()),
              patch.dict(os.environ,HERETIC_INK_DISK="1"),patch("_thread.interrupt_main")):
            worker = threading.Thread(target=q.listen_for_cancel,daemon=True)
            worker.start()
            try:
                sender.write(b"cancel\ncheckpoint "+json.dumps(folder,ensure_ascii=False).encode()+b"\n")
                self.assertEqual(guard._replies.get(timeout=3),folder)
            finally:
                sender.close()
                worker.join(timeout=3)
            self.assertFalse(worker.is_alive())
            line = json.dumps({"checkpoint":folder},ensure_ascii=False).encode()+b"\n"
            with patch.object(tui_bridge,"_command_bytes",return_value=[line[:35],line[35:]]):
                tui_bridge._commands()
            self.assertEqual(guard._replies.get(timeout=3),folder)
