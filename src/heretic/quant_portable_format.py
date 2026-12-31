# SPDX-License-Identifier: AGPL-3.0-or-later
"""GGUF transport for architectures without a native text converter.

The custom "heretic" architecture records HF tensor names, dtypes, shapes and
tokenizer assets. Its loader unpacks blocks on the CPU, without importing any
model-provided Python. Restoring the original dtype does not undo quantization.
"""
from __future__ import annotations

import argparse
import base64
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
from uuid import uuid4

import numpy as np

from . import disk_guard
from .qwen4_gguf import converter

ARCH = "heretic"
SCHEMA = "heretic.hf.v1"
TILE = 8 << 20
SHARD = 4 << 30
# A closed list keeps arbitrary filenames, paths and executable code out of exports.
_ASSETS = frozenset({
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "added_tokens.json", "special_tokens_map.json", "vocab.json", "vocab.txt",
    "merges.txt", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model",
    "tiktoken.model", "tokenizer.tiktoken", "qwen.tiktoken", "tekken.json",
    "chat_template.jinja", "chat_template.json", "processor_config.json",
    "preprocessor_config.json", "image_processor_config.json", "video_preprocessor_config.json",
    "feature_extractor_config.json", "params.json", "tokenizer.model.v3",
})
_ASSET_PATHS = _ASSETS | {"tokenizer-compat/" + asset for asset in _ASSETS}
_FLOATS = {"BF16", "F16", "F32"}
_DTYPE = {"F16": "<f2", "F32": "<f4", "F64": "<f8", "I8": "i1",
          "I16": "<i2", "I32": "<i4", "I64": "<i8", "BF16": "u1"}


def _layout(shape, dtype, length):
    # Other safetensors types (including unsigned and packed dtypes) are stored
    # byte-for-byte. GGML operators must never interpret them as float weights.
    if dtype not in _DTYPE:
        return "I8", (length,), np.dtype("i1")
    itemsize = 2 if dtype == "BF16" else np.dtype(_DTYPE[dtype]).itemsize
    if math.prod(shape) * itemsize != length:
        raise ValueError(f"Inconsistent {dtype} tensor length")
    logical = shape or (1,)
    if len(logical) > 4:
        logical = (math.prod(logical[:-1]), logical[-1])
    return dtype, logical, np.dtype(_DTYPE[dtype])


def _read(entry, start, count, shape, dtype):
    with entry.reader() as src:
        src.seek(entry.offset + start)
        data = np.fromfile(src, dtype=dtype, count=count // dtype.itemsize)
    if data.nbytes != count:
        raise EOFError(f"Truncated input tensor in {entry.file.name}")
    return data.reshape(-1, shape[-1])


def _lazy(gguf, entry):
    kind, dims, np_type = _layout(entry.shape, entry.dtype, entry.length)
    if kind == "BF16":
        dims = (*dims[:-1], dims[-1] * 2)
    row_bytes = max(1, dims[-1] * np_type.itemsize)
    step = max(1, TILE // row_bytes) * row_bytes
    loaders = [partial(_read, entry, start, min(step, entry.length - start), dims, np_type)
               for start in range(0, entry.length, step)]
    return gguf.LazyChunkedTensor(loaders, dims, np_type), gguf.GGMLQuantizationType[kind]


def _assets(folder):
    for rel in sorted(_ASSET_PATHS):
        path = folder / rel
        if not path.is_file():
            continue
        if path.resolve() != path:
            raise ValueError(f"Unexpected linked asset {rel}")
        data = path.read_bytes()
        yield rel, {"sha256": hashlib.sha256(data).hexdigest(),
                    "data": base64.b64encode(data).decode("ascii")}


class PortableModel:
    """Same lazy tensor and metadata interface as conversion.TextModel."""

    def __init__(self, folder, store, config, path, name):
        self.folder = Path(folder).resolve(strict=True)
        if self.folder != store.root or config != json.loads((self.folder / "config.json").read_bytes()):
            raise ValueError("Portable export requires the exact source configuration")
        gguf = converter()[0]
        self.ftype = gguf.LlamaFileType.MOSTLY_BF16
        self.gguf_writer = writer = gguf.GGUFWriter(path, arch=ARCH)
        self.original_names = {}
        self._records = []
        writer.add_name(name)
        for i, (original, entry) in enumerate(store.entries.items()):
            alias = original
            if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,63}", alias):
                # Preserve the suffix so weight and normalization rules can still run.
                alias = f"h.{i}." + ("weight" if original.endswith(".weight") else "tensor")
                while alias in store.entries or alias in self.original_names:
                    alias = "_" + alias
            self.original_names[alias] = original
            tensor, kind = _lazy(gguf, entry)
            writer.add_tensor(alias, tensor, raw_dtype=kind)
            self._records.append((alias, original, entry.dtype, entry.shape, entry.length))

    def prepare_metadata(self, vocab_only=False):
        if vocab_only:
            raise ValueError("A portable archive must include its weights")
        writer = self.gguf_writer
        writer.add_file_type(int(self.ftype))
        writer.add_quantization_version(converter()[0].GGML_QUANT_VERSION)
        writer.add_string("heretic.schema", SCHEMA)
        writer.add_string("heretic.weights", json.dumps(self._records, separators=(",", ":")))
        writer.add_string("heretic.assets", json.dumps(dict(_assets(self.folder)), separators=(",", ":")))


def build(folder, store, config, path, name):
    return PortableModel(folder, store, config, path, name)


def _field(reader, name):
    field = reader.get_field(name)
    if field is None:
        raise ValueError(f"Missing metadata {name}")
    return field.contents()


def _records(reader):
    if _field(reader, "general.architecture") != ARCH or _field(reader, "heretic.schema") != SCHEMA:
        raise ValueError("Expected a Heretic HF GGUF archive")
    tensors = {t.name: t for t in reader.tensors}
    names, aliases = set(), set()
    manifest = json.loads(_field(reader, "heretic.weights"))
    mapped = {entry[0] for entry in manifest}
    for alias, name, dtype, dims, length in manifest:
        if (not isinstance(name, str) or name == "__metadata__" or name in names
                or alias in aliases or alias not in tensors or not isinstance(dtype, str)
                or not isinstance(dims, list) or any(type(d) is not int or d < 0 for d in dims)
                or type(length) is not int or length < 0):
            raise ValueError("Invalid portable tensor manifest")
        tensor = tensors[alias]
        kind, logical, _ = _layout(tuple(dims), dtype, length)
        raw = tensor.tensor_type.name == kind
        if (tuple(map(int, tensor.shape[::-1])) != logical or (raw and tensor.n_bytes != length)
                or (not raw and dtype not in _FLOATS)):
            raise ValueError(f"Unexpected layout for {name}")
        names.add(name)
        aliases.add(alias)
        scale = None
        if tensor.tensor_type.name == "NVFP4":
            key = alias.removesuffix(".weight") + ".scale"
            if key in tensors and key not in mapped:
                scale = tensors[key].data.reshape(-1)
                if (scale.size not in (1, dims[0]) or not np.isfinite(scale).all() or (scale <= 0).any()):
                    raise ValueError(f"Invalid scale for {name}")
        yield name, dtype, dims, length, tensor, raw, scale


def _write_tensor(out, gguf, record):
    name, dtype, dims, length, tensor, raw, scale = record
    start = out.tell()
    data = tensor.data.view(np.uint8).reshape(-1)
    if raw:
        for pos in range(0, data.size, TILE):
            out.write(memoryview(data[pos:pos + TILE]))
    else:
        block, size = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
        step = max(1, TILE // (4 * block))
        blocks = data.reshape(-1, size)
        for pos in range(0, len(blocks), step):
            # Dequantize a full tile in one call. The NumPy backend otherwise
            # iterates over groups of just 16 quantization blocks in Python.
            packed = blocks[pos:pos + step].reshape(1, -1)
            values = gguf.dequantize(packed, tensor.tensor_type).reshape(-1, block)
            if scale is not None:
                if scale.size == 1:
                    values = values * scale[0]
                else:
                    indices = np.arange(pos, pos + len(values)) // (len(blocks) // scale.size)
                    values = values * scale[indices, None]
            if dtype == "BF16":
                values = gguf.quantize(values.reshape(1, -1), gguf.GGMLQuantizationType.BF16)
            else:
                values = values.astype(_DTYPE[dtype], copy=False)
            out.write(memoryview(np.ascontiguousarray(values)).cast("B"))
    if out.tell() - start != length:
        raise ValueError(f"Unexpected restored size for {name}")


def _shard(path, gguf, records):
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, dtype, dims, length, *_ in records:
        header[name] = dict(dtype=dtype, shape=dims, data_offsets=[offset, offset + length])
        offset += length
    metadata = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
    metadata += b" " * (-len(metadata) % 8)
    if len(metadata) > 100_000_000:
        raise ValueError("Safetensors metadata exceeds the format limit")
    with path.open("xb") as out:
        out.write(struct.pack("<Q", len(metadata)))
        out.write(metadata)
        for record in records:
            disk_guard.check(path.parent)
            _write_tensor(out, gguf, record)
        out.flush()
        os.fsync(out.fileno())


def restore(path, destination, *, shard_bytes=SHARD):
    """Restore a new safetensors directory, never overwriting previous results."""
    if shard_bytes < 1:
        raise ValueError("Invalid shard size")
    path = Path(path).resolve(strict=True)
    destination = Path(destination).absolute()
    if os.path.lexists(destination) or destination != destination.resolve():
        raise FileExistsError(destination)
    gguf = converter()[0]
    reader = gguf.GGUFReader(str(path))
    records = list(_records(reader))
    assets = json.loads(_field(reader, "heretic.assets"))
    if not records or "config.json" not in assets or not set(assets) <= _ASSET_PATHS:
        raise ValueError("Incomplete archive or unexpected asset path")
    total = sum(r[3] for r in records)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < total + (1 << 30):
        raise OSError("Insufficient space for restored tensors and 1 GiB reserve")
    tmp = destination.with_name("." + destination.name + "." + uuid4().hex[:10] + ".partial")
    tmp.mkdir()
    for rel, asset in assets.items():
        data = base64.b64decode(asset["data"], validate=True)
        if hashlib.sha256(data).hexdigest() != asset["sha256"]:
            raise ValueError(f"Asset checksum mismatch for {rel}")
        target = tmp / rel
        target.parent.mkdir(exist_ok=True)
        with target.open("xb") as out:
            out.write(data)
    shards = [[]]
    size = 0
    for record in records:
        if shards[-1] and (size + record[3] > shard_bytes or len(shards[-1]) >= 100_000):
            shards.append([])
            size = 0
        shards[-1].append(record)
        size += record[3]
    index = {}
    for i, shard in enumerate(shards, 1):
        filename = ("model.safetensors" if len(shards) == 1 else
                    f"model-{i:05d}-of-{len(shards):05d}.safetensors")
        _shard(tmp / filename, gguf, shard)
        index.update((record[0], filename) for record in shard)
    if len(shards) > 1:
        with (tmp / "model.safetensors.index.json").open("x", encoding="utf8") as out:
            json.dump({"metadata": {"total_size": total}, "weight_map": index}, out, ensure_ascii=False)
    tmp.rename(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("new_folder", type=Path)
    args = parser.parse_args()
    print(restore(args.gguf, args.new_folder))
