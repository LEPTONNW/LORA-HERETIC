# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native GGUF routing tests. No server or hardware starts here."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from heretic import quantization as q, quant_portable_serving as serving, trial_chat as chat, qwen4_nvfp4 as nv


class ServingTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name).resolve()
        self.folder = self.root / "hf"
        self.folder.mkdir()
        self.cfg = {"model_type": "qwen4_moe", "text_config": {
            "hidden_size": 512, "num_key_value_heads": 2, "num_attention_heads": 8,
            "eos_token_id": 123, "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"]}}
        (self.folder / "config.json").write_text(json.dumps(self.cfg))
        self.expected = {"blk.0.attn_q.weight": {"bytes": 100}, "blk.1.ffn_up.weight": {"bytes": 200},
                         "blk.2.nextn_ext.weight": {"bytes": 30}, "token_embd.weight": {"bytes": 40},
                         "per_layer_token_embd.weight": {"bytes": 75}, "output.weight": {"bytes": 7}}
        self.enterContext(patch.object(q, "QUANTIZATION", self.root / "quantization"))

    def test_dynamic_costs_and_cache(self):
        info = serving.metadata(self.expected, self.folder, self.cfg)
        self.assertEqual(info["layer_bytes"], [100, 200, 30, 7])
        self.assertEqual(info["lookup"], 115)
        costs = serving.cache_bytes(self.cfg, 3, 32768, chat.CACHES["Q8"])
        self.assertEqual(costs[1:], [2 * 2 * 64 * 32768 * 34 // 32] * 2 + [0])
        self.assertLess(costs[0], costs[1])
        self.assertEqual(chat.fit_layers(costs, 100, (0, 8 << 30), (0, 8 << 30), (90, 90)), 4)
        gen = serving.generation(self.folder)
        self.assertEqual(gen["eos_token_id"], [123])
        self.assertIn("temperature", gen)

    def test_compat_tokenizer_and_native_connection(self):
        from tokenizers import Tokenizer, models
        compat = self.folder / "tokenizer-compat"
        compat.mkdir()
        tok = Tokenizer(models.WordLevel({"[UNK]":0, "<think>":1, "</think>":2}, unk_token="[UNK]"))
        tok.save(str(compat / "tokenizer.json"))
        (compat / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class":"PreTrainedTokenizerFast"}))
        (compat / "chat_template.jinja").write_text("{{ messages[0].content }}")
        (compat / "unused.safetensors").write_bytes(b"test")
        meta = serving.metadata(self.expected, self.folder, self.cfg)
        meta.update(pipeline="portable-gsq-v1", container="gguf", architecture="qwen4",
                    tokenizer=q.retain_tokenizer(self.folder), profile="IQ2_S")
        self.assertNotEqual(meta["tokenizer"], meta["chat_tokenizer"])
        chat_path = q.tokenizer_folder(meta["chat_tokenizer"])
        self.assertFalse((chat_path / "unused.safetensors").exists())
        engine = chat.Engine()
        self.addCleanup(engine.close)
        path = self.root / "mock.gguf"
        path.write_bytes(b"header")
        with (patch.object(q, "resolve_model", return_value=(path, meta)),
              patch.object(q, "guard_model", side_effect=lambda key, path: path.open("rb")),
              patch("heretic.trial_runtime.ensure_torch"), patch("heretic.trial_runtime.configure"),
              patch.object(chat, "gpu_split", return_value=3) as split,
              patch.object(chat, "emit"), patch.object(engine, "start_decoder") as start):
            engine.connect({"gguf":"mock", "kv":"Q8"})
            self.assertTrue(split.call_args.kwargs["portable"])
            self.assertEqual(engine.layer_count, 4)
            self.assertEqual(start.call_args.args[0], path)
            self.assertEqual(engine.tokenizer.markers, (1,2))
        (chat_path/"tokenizer_config.json").write_text("{}")
        with self.assertRaises(ValueError):
            serving.ChatTokenizer(meta, self.folder)

    def test_exclude_archives_from_catalog_and_direct_selection(self):
        native = dict(architecture="llama", pipeline="portable-gsq-v1", container="gguf")
        archive = dict(native, container="heretic")
        self.assertFalse(serving.servable(archive))
        self.assertTrue(serving.servable(native))
        with (patch.object(q, "models", return_value=[({"id":"a"}, None, native), ({"id":"b"}, None, archive)]),
              patch.object(chat, "staged_journal", return_value=self.root/"not-there"),
              patch("heretic.trial_runtime.iq_prefill_available", return_value=False)):
            self.assertEqual(chat.catalog()["ggufs"], [{"id":"a"}])
        with (patch.object(q, "resolve_model", return_value=(None, archive)), self.assertRaises(ValueError)):
            chat.Engine().connect({"gguf":"b"})

    def test_qwen4_dual_export_discovery_before_and_after_indexing(self):
        from heretic import ink_status

        self.enterContext(patch.object(q, "ROOT", self.root))
        self.enterContext(patch.object(q, "CACHE", self.root/"cache"))
        self.enterContext(patch.object(chat, "staged_journal", return_value=self.root/"missing"))
        self.enterContext(patch("heretic.trial_runtime.iq_prefill_available", return_value=False))
        path = q.destination("Trial-062-NVFP4", "NVFP4")
        path.parent.mkdir(parents=True)
        staged = self.root/path.name
        staged.write_bytes(b"mock GGUF")
        compat = staged.with_suffix("")/"tokenizer-compat"
        compat.mkdir(parents=True)
        (compat/"tokenizer.json").write_text("{}")
        (compat.parent/"config.json").write_text(json.dumps(self.cfg))
        size = staged.stat().st_size
        entry = dict(bytes=size, sha256=nv.digest(staged), tensors=len(self.expected))
        receipt = dict(model="qwen4-35b-a3b", profile="NVFP4", recipe=nv.RECIPE, exporter="LORA HERETIC",
                       source="output/Trial-062", gsq_rco=False, safetensors_directory=path.stem,
                       size=size, files={path.name: entry})
        inventory = {name: dict(row, elements=100) for name, row in self.expected.items()}
        with patch.object(nv, "_inventory", return_value=inventory):
            indexed = nv.serving_record(staged, receipt)
        staged.rename(path)
        compat.parent.rename(path.with_suffix(""))
        self.assertEqual(indexed["id"], q.file_key(path))
        self.assertFalse(indexed["gsq_rco"])
        self.assertEqual(indexed["layer_bytes"], [100, 200, 30, 7])
        self.assertEqual(indexed["lookup"], 115)
        self.assertNotEqual(indexed["chat_tokenizer"], indexed["tokenizer"])
        side = path.with_suffix(".gguf.json")
        projector = path.with_name("mmproj-"+path.name)
        projector.write_bytes(path.read_bytes())
        projector.with_suffix(".gguf.json").write_text(json.dumps(receipt))
        for meta in (receipt, indexed):
            side.write_text(json.dumps(meta))
            with patch.object(nv, "_inventory", side_effect=AssertionError("expensive polling")):
                tui, = ink_status._catalog()
                web, = chat.catalog()["ggufs"]
                self.assertEqual(tui["id"], web["id"])
                self.assertEqual(web["id"], q.file_key(path))
                self.assertTrue(tui["servingOnly"] and web["portable"])
                self.assertEqual(q.resolve_model(web["id"])[0], path)
        for invalid in (dict(receipt, recipe="unrecognized"), dict(receipt, files={}),
                        dict(receipt, size=size+1), dict(indexed, id="0"*32),
                        dict(indexed, sha256="0"*64)):
            side.write_text(json.dumps(invalid))
            self.assertEqual(list(q.models()), [])
