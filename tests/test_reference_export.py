# SPDX-License-Identifier: AGPL-3.0-or-later
"""No model, network, GPU, or evaluation data needed."""
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from heretic import history_export as history, reference_export as ref
from heretic.layer_stream import Checkpoint, AdapterFactors


class ReferenceExportTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.base = self.root / "models"
        self.base.mkdir()
        self.out = self.root / "output"
        self.journal = self.root / "models.jsonl"
        self.refs = self.root / "references"
        self.refs.mkdir()
        self.enterContext(patch.object(history, "MODEL", self.base))
        self.enterContext(patch.object(history, "OUTPUT", self.out))
        self.enterContext(patch.object(history, "active_journal", return_value=self.journal))
        text = dict(num_hidden_layers=40, hidden_size=2048, moe_intermediate_size=512,
                    num_experts=256, num_experts_per_tok=8, split_ngram_parts=128,
                    ple_layer_ids=[2], hc_count=4)
        (self.base / "config.json").write_text(json.dumps(dict(model_type="qwen4_moe", text_config=text)))
        (self.base / "tiktoken.model").write_bytes(b"mock")
        self.weights = dict(experts=torch.arange(24).reshape(4, 2, 3).bfloat16(),
                            embed=torch.ones(5, 2, dtype=torch.bfloat16),
                            unchanged=torch.arange(3).bfloat16())
        save_file(self.weights, self.base / "model.safetensors")
        self.sig = Checkpoint(self.base).signature
        self.run = "c"*32
        settings = dict(model=str(self.base), max_shard_size=48, trial_format="BF16", layer_run_id=self.run)
        study = dict(settings=json.dumps(settings), layer_model=self.sig, finished=True)
        self.journal.write_bytes(json.dumps(dict(op_code=2, user_attr=study)).encode()+b"\n")
        self.record = dict(kind="manual-reference", trial=101, run_id=self.run, layer_model=self.sig,
                           precision="BF16", model="Qwen/Qwen4-35B-A3B", title="AtomicChat v1.8",
                           source=ref.SOURCE, evaluated=False, reference_settings=ref.SETTINGS)
        self.path = self.refs / "Trial-101.json"
        self.path.write_bytes(json.dumps(self.record).encode())

    def export(self, kind="merged", token=None):
        token = token or hashlib.sha256(self.path.read_bytes()).hexdigest()
        return history.export(101, self.run, self.sig, "BF16", kind, lambda *a, **kw: None,
                              reference_sha256=token)

    def test_merged_experts_and_embedding(self):
        before = self.journal.read_bytes()
        a = torch.arange(12).reshape(4, 1, 3).float() / 7
        b = torch.arange(8).reshape(4, 2, 1).float() / 3
        ea = torch.arange(5).reshape(5, 1).float()
        eb = torch.tensor([[.5], [-.125]])
        projections = dict(experts=AdapterFactors(a,b,ref.SCALE),
                           embed=AdapterFactors(*ref.to_hf("token_embd.weight", ea, eb, (5,2)), ref.SCALE))
        with patch.object(ref, "factors", return_value=projections), patch("heretic.layer_stream.CHUNK", 24):
            folder = self.export()
            other = self.export()
        self.assertNotEqual(folder, other)
        result = {}
        for file in folder.glob("*.safetensors"):
            result.update(load_file(file))
        self.assertTrue(torch.equal(result["experts"], (self.weights["experts"] + (b @ a)*1.8).bfloat16()))
        self.assertTrue(torch.equal(result["embed"], (self.weights["embed"] + (ea @ eb.T)*1.8).bfloat16()))
        self.assertTrue(torch.equal(result["unchanged"], self.weights["unchanged"]))
        meta = json.loads((folder/"layerwise-ara.json").read_bytes())
        self.assertEqual(meta["plan"]["edited_tensors"], ["embed","experts"])
        self.assertIsNone(meta["scores"])
        self.assertEqual(self.journal.read_bytes(), before)
        self.assertEqual(self.sig, Checkpoint(self.base).signature)
        from heretic import quantization as quant
        with patch.multiple(quant, ROOT=self.root, MODEL=self.base, OUTPUT=self.out):
            item = next(s for s in quant.sources() if s["folder"] == "output/" + folder.name)
        self.assertEqual(item["name"],"Qwen4-35B-A3B-Heretic-Trial-101")
        self.assertTrue(item["portable"] and item["qwenNvfp4"])

    def test_reject_stale_unsupported_and_conflicting_selection_before_fetch(self):
        with patch.object(ref, "factors") as fetch:
            with self.assertRaises(ValueError):
                self.export("adapter")
            with self.assertRaises(ValueError):
                self.export(token="0"*64)
            data = self.path.read_bytes()
            self.path.write_bytes(data.replace(b'"v6_update": false', b'"v6_update": true'))
            with self.assertRaises(ValueError):
                self.export()
            self.path.write_bytes(data)
            with patch.object(history.shutil, "disk_usage") as space:
                space.return_value.free = 5
                with self.assertRaises(OSError):
                    self.export()
            with self.journal.open("ab") as file:
                file.write(b'{"op_code":8,"trial_id":100,"user_attr":{"index":101}}\n')
            with self.assertRaises(ValueError):
                self.export()
            fetch.assert_not_called()

    def test_layout_and_permutation(self):
        mapping = dict(ref.targets())
        self.assertEqual(len(set(mapping.values())),122)
        self.assertEqual(sum(".ssm_out." in k for k in mapping),30)
        self.assertEqual(sum(".ffn_down_exps." in k for k in mapping),40)
        raw = torch.arange(4096).view(16,2,128)
        a,_ = ref.to_hf("blk.0.ssm_out.weight",raw.transpose(0,1).reshape(1,4096),
                        torch.ones(2048,1),(2048,4096))
        self.assertTrue(torch.equal(a,raw.reshape(1,4096)))

    def test_download_reuse_and_invalid_payload(self):
        payload = b"release"
        def response(body):
            buf = io.BytesIO(body)
            buf.status = 200
            buf.geturl = lambda: "https://huggingface.co/file"
            return buf
        with patch.dict(ref.SOURCE, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()), \
                patch.object(ref.urllib.request, "urlopen", side_effect=[response(b"corrupt"),response(payload)]) as fetch:
            def get():
                return ref.adapter_file(self.refs,lambda *args,**kw: None)
            with self.assertRaises(ValueError):
                get()
            self.assertFalse((self.refs / ref.SOURCE["file"]).exists())
            self.assertEqual(get().read_bytes(),payload)
            self.assertEqual(get().read_bytes(),payload)
            self.assertEqual(fetch.call_count,2)
