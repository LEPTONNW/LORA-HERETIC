# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from heretic.layer_stream import Checkpoint
from heretic.quant_portable_format import build, restore
from heretic.qwen4_gguf import converter


def _write(model, path):
    writer = model.gguf_writer
    try:
        model.prepare_metadata()
        writer.write_header_to_file(path=path)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=False)
    finally:
        writer.close()


class PortableFormatTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "source"
        self.folder.mkdir()
        self.path = self.root / "portable.gguf"
        self.target = self.root / "restored"
        self.config = {"model_type": "custom-unregistered", "auto_map": {"AutoModel": "unknown.Code"}}
        (self.folder / "config.json").write_text(json.dumps(self.config))
        (self.folder / "tokenizer.model").write_bytes(bytes(range(256)))
        (self.folder / "configuration.py").write_text("raise AssertionError")
        self.long_key = "model.experts.12." + "layer." * 16 + "weight"
        self.weights = {
            self.long_key: torch.linspace(-1, 1, 8 * 256).reshape(2, 4, 256).bfloat16(),
            "projection.weight": torch.arange(1024).reshape(4, 256).half(),
            "dtype.weight": torch.ones(3, 4, 3, 2, 1),
            "state": torch.arange(9, dtype=torch.int64),
            "mask": torch.tensor([True, False]),
            "empty": torch.empty(2, 0),
            "scale": torch.tensor(1.0, dtype=torch.bfloat16),
        }
        save_file(self.weights, self.folder / "model.safetensors")

    def model(self):
        store = Checkpoint(self.folder)
        return build(self.folder, store, self.config, self.path, "mock")

    def test_archive_only_and_sharded_restore(self):
        model = self.model()
        self.assertTrue(all(len(key) < 64 for key in model.original_names))
        self.assertIn(self.long_key, model.original_names.values())
        _write(model, self.path)
        restore(self.path, self.target, shard_bytes=1024)
        mapping = json.loads((self.target / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.assertEqual(mapping.keys(), self.weights.keys())
        for name, expected in self.weights.items():
            tensor = load_file(self.target / mapping[name])[name]
            self.assertEqual(tensor.dtype, expected.dtype)
            self.assertTrue(torch.equal(tensor, expected))
        for rel in ("config.json", "tokenizer.model"):
            self.assertEqual((self.target / rel).read_bytes(), (self.folder / rel).read_bytes())
        self.assertFalse((self.target / "configuration.py").exists())
        with self.assertRaises(FileExistsError):
            restore(self.path, self.target)

    def test_restore_mixed_quantized_blocks(self):
        model = self.model()
        gguf = converter()[0]
        Q = gguf.GGMLQuantizationType
        model.ftype = gguf.LlamaFileType.MOSTLY_Q8_0
        stored = model.gguf_writer.tensors[0]
        expected = dict(self.weights)
        for key, name in model.original_names.items():
            if name not in (self.long_key, "projection.weight"):
                continue
            kind = Q.NVFP4 if name == self.long_key else Q.Q8_0
            array = self.weights[name].float().numpy()
            if kind == Q.NVFP4:
                # One superblock has four unit UE4M3 scales and 32 E2M1 bytes.
                packed = np.full((2, 4, 4, 36), 0x32, dtype=np.uint8)
                packed[..., :4] = 0x38
                packed = packed.reshape(2, 4, -1)
            else:
                packed = gguf.quantize(array, kind)
            stored[key].tensor = packed
            stored[key].dtype = kind
            stored[key].nbytes = packed.nbytes
            decoded = gguf.dequantize(packed, kind)
            if kind == Q.NVFP4:
                scales = np.array([0.5, 2.0], dtype=np.float32)
                model.gguf_writer.add_tensor(key.removesuffix(".weight") + ".scale", scales)
                decoded *= scales[:, None, None]
            expected[name] = torch.from_numpy(decoded).to(self.weights[name].dtype)
        _write(model, self.path)
        restore(self.path, self.target)
        actual = load_file(self.target / "model.safetensors")
        self.assertEqual(actual.keys(), expected.keys())
        for k, value in expected.items():
            self.assertTrue(torch.equal(value, actual[k]), k)

    def test_reject_unexpected_asset_path(self):
        model = self.model()
        model.prepare_metadata()
        writer = model.gguf_writer
        metadata = writer.kv_data[0]["heretic.assets"]
        assets = json.loads(metadata.value)
        assets["../escaped"] = assets["config.json"]
        metadata.value = json.dumps(assets)
        writer.write_header_to_file(path=self.path)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=False)
        writer.close()
        with self.assertRaises(ValueError):
            restore(self.path, self.target)
        self.assertFalse((self.root / "escaped").exists())
        self.assertFalse(self.target.exists())

    def test_restore_all_mixed_block_types(self):
        from heretic.quant_budget import WIDE_ORDER

        gguf = converter()[0]
        kinds = (*WIDE_ORDER, "Q3_K", "Q5_K", "Q6_K", "NVFP4")
        save_file({k: torch.zeros(2, 256, dtype=torch.bfloat16) for k in kinds},
                  self.folder / "model.safetensors")
        model = self.model()
        expected = {}
        for name in kinds:
            kind = gguf.GGMLQuantizationType[name]
            block, size = gguf.GGML_QUANT_SIZES[kind]
            data = np.full((2, 256 // block * size), 0x11, dtype=np.uint8)
            data[1, :] = 0x22
            tensor = model.gguf_writer.tensors[0][name]
            tensor.tensor, tensor.dtype, tensor.nbytes = data, kind, data.nbytes
            values = torch.from_numpy(gguf.dequantize(data, kind)).bfloat16()
            self.assertTrue(torch.isfinite(values).all() and values.abs().any(), name)
            expected[name] = values
        _write(model, self.path)
        restore(self.path, self.target)
        actual = load_file(self.target / "model.safetensors")
        self.assertEqual(actual.keys(), expected.keys())
        for name in kinds:
            self.assertTrue(torch.equal(actual[name], expected[name]), name)
