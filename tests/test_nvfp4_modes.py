# SPDX-License-Identifier: AGPL-3.0-or-later
"""Input policies and checkpoints, using only synthetic data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from heretic import nvfp4_modes as modes, quant_resume as resume, quantization as quant
from heretic import trial_chat as chat, trial_runtime as runtime


class ModeTests(TestCase):
    def test_new_and_resumed_dispatch_keep_precision(self):
        with TemporaryDirectory() as tmp, patch.object(resume, "HOME", Path(tmp).resolve()):
            for mode in modes.ACTIVATIONS:
                name = f"demo-NVFP4-{mode}-Fast"
                args = ["--nvfp4-mode", mode, "models", "NVFP4", name]
                with self.subTest(mode=mode), resume.session(args):
                    job = resume.active
                    key = job.key
                    with patch.object(quant,"run") as run:
                        quant._dispatch(args)
                        self.assertEqual(run.call_args.kwargs["nvfp4_mode"],mode)
                        self.assertEqual(run.call_args.args,("models", "NVFP4", name))
                    modes.bind_mode(job,mode)
                    job.bind("models","NVFP4",name,"weights","tokenizer",job.folder,"mock",None)
                    self.assertEqual(json.loads(job.path("card.json").read_bytes())["nvfp4_mode"],mode)
                    # Reopen the in-progress state independently; no model or publication.
                    reopened=resume.Job(key)
                    self.assertEqual(reopened.state["args"],args)
                    modes.bind_mode(reopened,mode)
                    with self.assertRaises(ValueError):
                        modes.bind_mode(reopened,"W4A8" if mode=="W4A4" else "W4A4")
                    writer=Mock()
                    modes.write_mode(writer, reopened.state["nvfp4_mode"], ["b.weight", "a.weight"])
                    writer.add_string.assert_called_once_with("heretic.nvfp4_mode",mode)
                    if mode == "W4A4":
                        writer.add_tensor_extra_prec_a4.assert_not_called()
                    else:
                        writer.add_tensor_extra_prec_a4.assert_called_once_with(
                            ["a.weight", "b.weight"], [False, False])
                self.assertEqual(resume.pending(),[])

    def test_invalid_combinations_fail_before_start(self):
        with patch.object(quant,"run") as run:
            for args in (["--nvfp4-mode","W4A16","models","IQ2_S","test"],
                         ["--nvfp4-mode","Q8","models","NVFP4","test"],
                         ["--nvfp4-mode","W4A16"]):
                with self.assertRaises(ValueError):
                    quant._dispatch(args)
            run.assert_not_called()
        with self.assertRaises(ValueError):
            quant.run("models","NVFP4","demo",prior={"nvfp4_mode":"W4A8"},nvfp4_mode="W4A4")

    def test_gpu_activation_and_overrides(self):
        gpu={"cc":"12.0","driver":13020}
        with patch.object(runtime,"nvfp4_available",return_value=True):
            for mode,activation in modes.ACTIVATIONS.items():
                meta={"profile":"NVFP4","nvfp4_mode":mode}
                for requested in (None,"auto",activation):
                    self.assertEqual(chat.gguf_activation(meta,requested,gpu),(activation,activation!="q8"))
                self.assertEqual(chat.gguf_activation(meta,"q8",gpu),("q8",False))
            legacy={"profile":"NVFP4"}
            self.assertEqual(chat.gguf_activation(legacy,"bf16",gpu),("bf16",True))
            self.assertEqual(chat.gguf_activation({"profile":"IQ3_S"},"fp4",gpu),("fp4",False))
            with self.assertRaises(ValueError):
                chat.gguf_activation({"profile":"Q8_0"},"bf16",gpu)
            with self.assertRaises(ValueError):
                chat.gguf_activation(dict(legacy,nvfp4_mode="W4A4"),"auto",dict(gpu,cc="8.6"))
        with patch.object(runtime,"nvfp4_available",return_value=False):
            self.assertEqual(chat.gguf_activation(legacy,None,gpu),("fp4",False))
            for mode in ("W4A4","W4A16"):
                with self.assertRaises(RuntimeError):
                    chat.gguf_activation(dict(legacy,nvfp4_mode=mode),"auto",gpu)

    def test_legacy_checkpoint_does_not_change_header(self):
        job=Mock(state={"identity":{"profile":"NVFP4"}})
        modes.bind_mode(job,None)
        writer=Mock()
        modes.write_mode(writer,None)
        writer.add_string.assert_not_called()
        with self.assertRaises(ValueError):
            modes.bind_mode(job,"W4A4")

    def test_catalog_passes_saved_mode_to_server(self):
        with (TemporaryDirectory() as tmp, patch.object(quant,"ROOT",Path(tmp).resolve()),
              patch.object(quant,"QUANTIZATION",Path(tmp).resolve()/"quantization"),
              patch.object(quant,"loop_count",return_value=0)):
            model=quant.destination("sample-NVFP4-W4A16-Fast","NVFP4")
            model.parent.mkdir(parents=True)
            model.write_bytes(b"mock")
            meta=dict(id=quant.file_key(model),size=4,profile="NVFP4",model="gemma4-31b",nvfp4_mode="W4A16")
            side=model.with_suffix(".gguf.json")
            side.write_text(json.dumps(meta))
            (item,_,record),=quant.models()
            self.assertEqual(item["nvfp4_mode"],record["nvfp4_mode"])
            side.write_text(json.dumps(dict(meta,nvfp4_mode="unexpected")))
            self.assertEqual(list(quant.models()),[])
