# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the trial base and PEFT deltas directly into caller-owned Windows handles."""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .project_paths import ROOT as PROJECT, tools_directory

TOOLS = tools_directory()
SOURCE = Path(os.environ.get("HERETIC_CHAT_SOURCE", TOOLS / "llama.cpp-b12977"))
CUDA = Path(os.environ.get("HERETIC_CHAT_CUDA", TOOLS / "cuda-b12977"))
RUNTIME = Path(os.environ.get("HERETIC_CHAT_RUNTIME", TOOLS / "runtime-b12977"))


def quantizer():
    """Load the Trial codecs for CPU conversions without initializing a CUDA backend."""
    # prepare_windows installs the same CPU codec even when chat hasn't run yet.
    packaged = TOOLS / "bin-b12977"
    if ("HERETIC_CHAT_CUDA" not in os.environ
            and (not (CUDA / "ggml-base.dll").is_file() or not RUNTIME.is_dir())
            and (packaged / "ggml-base.dll").is_file()):
        with os.add_dll_directory(str(packaged)):
            return C.CDLL(str(packaged / "ggml-base.dll"))
    with os.add_dll_directory(str(CUDA)), os.add_dll_directory(str(RUNTIME)):
        return C.CDLL(str(CUDA / "ggml-base.dll"))


def _tools():
    # Use the same converter and GGUF tensor layout as this installation of ggml.
    old = sys.path[:]
    try:
        sys.path[:0] = [str(SOURCE / "gguf-py"), str(SOURCE)]
        import gguf
        from conversion.gemma import Gemma4Model
        from gguf.gguf_writer import WriterState
    finally:
        sys.path[:] = old
    if not Path(gguf.__file__).resolve().is_relative_to(SOURCE):
        raise RuntimeError("A different GGUF package was already imported.")
    return gguf, Gemma4Model, WriterState


def _attach(writer, file, state):
    # The writer must never reopen the file by path (Windows delete-on-close).
    writer.fout = [file]
    writer.state = state.EMPTY
    writer.write_header_to_file()
    writer.write_kv_data_to_file()


@dataclass(frozen=True)
class PackedWeight:
    offset: int
    length: int
    kind: str
    scale: float


@dataclass
class TrialBase:
    precision: str
    projections: dict[str, str]
    weights: dict[str, PackedWeight]
    layer_bytes: list[int]
    input_bytes: int
    digest: str


def _plan(tensors, q, precision):
    matrix = q.Q5_K if precision == "Q5_K_M" else {
        "Q8_0": q.Q8_0, "NVFP4": q.NVFP4, "Q6_K": q.Q6_K, "Q4_K_M": q.Q4_K
    }[precision]
    result = {}
    for key, tensor in tensors.items():
        if tensor.dtype == q.F32 and len(tensor.shape) == 1:
            result[key] = q.F32
        elif tensor.dtype == q.BF16 and len(tensor.shape) == 2:
            result[key] = matrix
        else:
            raise ValueError(f"Unexpected source type or shape for {key}")
    if (Counter(result.values()) != {q.F32: 422, matrix: 411}
            or result.get("token_embd.weight") != matrix):
        raise ValueError("Expected the Gemma 4 31B Dense precision map.")
    if precision in ("Q4_K_M", "Q5_K_M"):
        # The shared embedding also serves as the output head. Full attention
        # layers in this model do not have a separate V projection.
        result["token_embd.weight"] = q.Q6_K
        for suffix, count in (("attn_v", 50), ("ffn_down", 60)):
            keys = [f"blk.{i}.{suffix}.weight" for i in range(60)]
            present = [key for key in keys if key in tensors]
            if len(present) != count:
                raise ValueError(f"Unexpected {suffix} projection count.")
            for i, key in enumerate(present):
                if i < count // 8 or i >= 7 * count // 8 or (i - count // 8) % 3 == 2:
                    result[key] = q.Q6_K
        if Counter(result.values()) != {q.F32: 422, matrix: 355, q.Q6_K: 56}:
            raise ValueError(f"Invalid {precision} precision map.")
    return result


def _weight_scale(raw):
    # Absolute BF16 bit patterns are monotonically ordered. Reduce in
    # chunks so a large projection needs only one small extra buffer.
    words = np.frombuffer(raw, dtype="<u2")
    step = 2**21
    peak = max(int((words[i:i + step] & 0x7FFF).max()) for i in range(0, len(words), step))
    if peak >= 0x7F80:
        raise ValueError("Non-finite BF16 projection weight.")
    if not peak:
        return np.float32(1)
    amax = np.array([peak << 16], dtype="<u4").view("<f4")[0]
    # b12977's UE4M3 encoder saturates the entire top exponent bin to
    # 448. Keep local scales in the regular range through 240. E2M1 max is 6.
    scale = np.float32(float(amax) / (6 * 240))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid NVFP4 matrix scale.")
    return scale


def _encoder(gg, q, formats):
    ptr, i64 = C.c_void_p, C.c_int64
    quant = gg.ggml_quantize_chunk
    quant.argtypes = [C.c_int, ptr, ptr, i64, i64, i64, ptr]
    quant.restype = C.c_size_t
    valid = gg.ggml_validate_row_data
    valid.argtypes = [C.c_int, ptr, C.c_size_t]
    valid.restype = C.c_bool
    row_size = gg.ggml_row_size
    row_size.argtypes = [C.c_int, i64]
    row_size.restype = C.c_size_t
    gg.ggml_quantize_init.argtypes = [C.c_int]
    gg.ggml_quantize_init.restype = None
    sizes = {q.NVFP4: (64, 36), q.Q8_0: (32, 34), q.Q6_K: (256, 210), q.Q4_K: (256, 144)}
    # b12977 export-only types selected by llama-quantize --dry-run.
    for name, size in {"IQ1_S": 50, "IQ1_M": 56, "IQ2_XXS": 66, "IQ4_XS": 136,
                       "IQ2_XS": 74, "IQ3_S": 110, "IQ3_XXS": 98, "IQ2_S": 82,
                       "Q2_K": 84, "Q3_K": 110, "Q5_K": 176}.items():
        if hasattr(q, name):
            sizes[getattr(q, name)] = (256, size)
    for fmt in set(formats) - {q.F32}:
        gg.ggml_quantize_init(int(fmt))
        length, size = sizes[fmt]
        if row_size(int(fmt), length) != size:
            raise RuntimeError(f"Unexpected ggml block size for {fmt.name}.")
    decode = gg.dequantize_row_nvfp4
    decode.argtypes = [ptr, ptr, i64]
    decode.restype = None

    def encode(raw, rows, cols, fmt, scale, importance=None):
        if len(raw) != 2 * rows * cols:
            raise EOFError("Incomplete BF16 input")
        # A BF16 bit pattern is the high half of the corresponding FP32 value.
        floats = np.frombuffer(raw, dtype="<u2").astype("<u4")
        floats <<= 16
        floats = floats.view("<f4")
        if not np.isfinite(floats).all():
            raise ValueError("Non-finite BF16 source weight.")
        if fmt == q.F32:
            data = floats.view(np.uint8)
        elif fmt in sizes:
            if scale != 1:
                floats /= scale
            data = np.empty(rows * row_size(int(fmt), cols), dtype=np.uint8)
            if importance is not None and (importance.dtype != np.float32 or importance.shape != (cols,)
                                           or not importance.flags.c_contiguous):
                raise ValueError("Invalid ggml importance matrix row")
            imatrix = None if importance is None else importance.ctypes.data
            if quant(int(fmt), floats.ctypes.data, data.ctypes.data, 0, rows, cols, imatrix) != data.nbytes:
                raise IOError("Incomplete ggml quantization")
            # This release's ggml_validate_row_data skips NVFP4 scale checks.
            if fmt == q.NVFP4 and data.reshape(-1, 36)[:, :4].max() >= 0x7F:
                raise ValueError("Invalid NVFP4 UE4M3 block scale.")
        else:
            raise ValueError(f"Unexpected trial tensor type {fmt}.")
        if not valid(int(fmt), data.ctypes.data, data.nbytes):
            raise ValueError("Invalid ggml row data")
        return data

    return encode, row_size, decode


def _write_input_lookup(file, decode, output_pos, output, scale, progress=None):
    """Expand the same NVFP4 codes for b12977's unscaled CPU GET_ROWS."""
    if output_pos is None or scale != 1:
        raise ValueError("Expected the unit-scale NVFP4 output before its input lookup.")
    rows, cols = output.shape
    row_bytes = cols // 64 * 36
    if cols % 64 or output.nbytes != rows * row_bytes or file.tell() < output_pos + output.nbytes:
        raise ValueError("Invalid NVFP4 output layout for the tied embedding.")
    # The delete-on-close GGUF is seekable. Read back bounded chunks from
    # the already encoded output, never a second copy of the original model.
    step = max(1, 2**21 // cols)
    values = np.empty(step * cols, dtype="<f4")
    for row in range(0, rows, step):
        count = min(step, rows - row)
        dest = file.tell()
        file.seek(output_pos + row * row_bytes)
        packed = np.frombuffer(file.read(count * row_bytes), dtype=np.uint8)
        if packed.nbytes != count * row_bytes:
            raise EOFError("Short read of the NVFP4 output matrix.")
        part = values[:count * cols]
        decode(packed.ctypes.data, part.ctypes.data, part.size)
        # With unit matrix scale, E2M1 times UE4M3 is exactly representable
        # in BF16. Reject any loss of precision in the CPU lookup.
        bits = part.view("<u4")
        if not np.isfinite(part).all() or (bits & 0xFFFF).any():
            raise ValueError("The input lookup would differ from the NVFP4 output.")
        file.seek(dest)
        file.write((bits >> 16).astype("<u2"))
        if progress:
            progress()


def _copy_packed(source, target, item, digest):
    source.seek(item.offset)
    remaining = item.length
    while remaining:
        raw = source.read(min(16 * 1024**2, remaining))
        if not raw or target.write(raw) != len(raw):
            raise IOError("Incomplete packed Trial matrix")
        digest.update(raw)
        remaining -= len(raw)


def write_base(stream, gg, file, precision, *, progress=None, export_name=None, reuse=None):
    """Write a text GGUF, optionally keeping exact codes from the evaluated Trial."""
    if reuse is not None and (not export_name or reuse[1].precision != precision):
        raise ValueError("Trial precision mismatch during merged export")
    from .utils import print
    store = stream.store
    if (not export_name and store.root != PROJECT / "models") or len(stream.layers) != 60:
        raise ValueError("Trial quantization expects the original local Gemma 4 31B in Heretic/models.")
    gguf, gemma, state = _tools()
    q = gguf.GGMLQuantizationType
    converter = gemma(
        store.root, gguf.LlamaFileType.MOSTLY_BF16, Path(file.name),
        model_name=export_name or "Gemma-4-31B-it-trial-base",
        hparams=json.loads((store.root / "config.json").read_bytes()),
    )
    converter.prepare_tensors()
    converter.prepare_metadata(vocab_only=False)
    writer = converter.gguf_writer
    tensors, = writer.tensors
    plan = _plan(tensors, q, precision)
    encode, row_size, decode = _encoder(gg, q, plan.values())
    writer.kv_data[0]["general.file_type"].value = int(getattr(gguf.LlamaFileType, "MOSTLY_" + precision))
    source = {}
    hf_names = {}
    projections = {}
    for name, entry in store.entries.items():
        if not name.startswith("model.language_model."):
            continue
        filtered = converter._source_tensor_names[name]
        key = converter.map_tensor_name(filtered)
        if key in source or converter.norm_shift(filtered) != 0 or entry.dtype != "BF16":
            raise ValueError(f"Unsupported BF16 mapping for {name}")
        source[key] = entry
        hf_names[key] = name
        # The startup conversion precedes PEFT attachment. Resolve from the
        # original shard names, then verify against the bound adapters at trial time.
        if name.endswith((".self_attn.o_proj.weight", ".mlp.down_proj.weight")):
            projections[name] = key
    if set(source) | {"rope_freqs.weight"} != set(tensors) or len(projections) != 120:
        raise ValueError("Incomplete Gemma 4 trial tensor mapping")
    # b12977 checks every NVFP4 tensor for a loaded .scale but only binds
    # scales on matmul tensors. Its tied TOKEN_EMBD fallback is a GET_ROWS
    # tensor even when duplicated for output. Give the head its own name.
    if "output.weight" in tensors or "token_embd.weight" not in source:
        raise ValueError("Expected the original shared Gemma 4 embedding.")
    # The TUI export uses the tied-embedding loader. Preserve the original
    # trial layout (and its digest) for temporary evaluation and restoration.
    tied = precision == "NVFP4" and bool(export_name)
    if precision == "NVFP4" and not tied:
        tensors["output.weight"] = tensors.pop("token_embd.weight")
        source["output.weight"] = source.pop("token_embd.weight")
        hf_names["output.weight"] = hf_names.pop("token_embd.weight")
        plan["output.weight"] = plan.pop("token_embd.weight")
    scale_keys = {}
    for key, tensor in tensors.items():
        if key == "rope_freqs.weight":
            if tensor.shape != (256,) or tensor.dtype != q.F32:
                raise ValueError("Unexpected Gemma 4 RoPE layout")
            continue
        entry = source[key]
        if tuple(tensor.shape) != entry.shape or len(entry.shape) not in (1, 2):
            raise ValueError(f"Unexpected dimensions for {key}")
        tensor.dtype = plan[key]
        if tensor.dtype != q.F32 and entry.shape[-1] % gguf.GGML_QUANT_SIZES[tensor.dtype][0]:
            raise ValueError(f"Incomplete {tensor.dtype.name} block for {key}")
        if tensor.dtype == q.NVFP4:
            if key not in ("output.weight", "token_embd.weight") and not (key.startswith("blk.") and key.endswith(".weight")):
                raise ValueError(f"Unexpected NVFP4 projection {key}")
            scale_keys[key] = key.removesuffix(".weight") + ".scale"
        tensor.nbytes = math.prod(entry.shape[:-1]) * row_size(int(tensor.dtype), entry.shape[-1])

    if precision == "NVFP4":
        head = "token_embd" if tied else "output"
        if len(scale_keys) != 411 or scale_keys.get(head + ".weight") != head + ".scale":
            raise ValueError("Incomplete Gemma 4 NVFP4 weight scale map.")
        if tied:
            from .nvfp4_modes import write_mode
            from .quant_resume import active
            if active is not None:
                write_mode(writer, active.state.get("nvfp4_mode"), scale_keys)
            writer.add_bool("heretic.nvfp4.tied_unit_scale", True)
        else:
            output = tensors["output.weight"]
            lookup_bytes = math.prod(output.shape) * 2
            writer.add_tensor_info(
                "token_embd.weight", output.shape, np.dtype("<u2"), lookup_bytes, raw_dtype=q.BF16
            )
        for name in scale_keys.values():
            writer.add_tensor_info(name, (1,), np.dtype("<f4"), 4)
        if len(writer.tensors) != 1 or any(
            name not in tensors or tensors[name].dtype != q.F32 or tensors[name].shape != (1,)
            for name in scale_keys.values()
        ):
            raise ValueError("Every NVFP4 matrix needs a scalar FP32 scale in the same GGUF.")
    _attach(writer, file, state)
    writer.write_ti_data_to_file()
    writer.write_padding(file, file.tell())
    payload = sum(writer.ggml_pad(t.nbytes, writer.data_alignment) for t in tensors.values())
    data_start = file.tell()
    next_report = 0.0

    def report(force=False):
        nonlocal next_report
        now = time.monotonic()
        if progress and (force or now >= next_report):
            progress(file.tell() - data_start, payload)
            next_report = now + 1

    available = shutil.disk_usage(Path(file.name).parent if export_name else PROJECT).free
    if available < payload:
        raise OSError(f"{export_name or 'Temporary'} {precision} needs {payload/1e9:.2f} GB. Only {available/1e9:.2f} GB available.")
    lookup_bytes = tensors["token_embd.weight"].nbytes
    layer_bytes = [0] * (len(stream.layers) + 1)
    for key, tensor in tensors.items():
        if key == "token_embd.weight" and precision == "NVFP4" and not tied:
            continue
        # The last GPU slot is the output layer. With tied GGML weights
        # the backend allocates a second copy of token_embd on that device.
        slot = int(key.split(".")[1]) if key.startswith("blk.") else -1
        layer_bytes[slot] += tensor.nbytes
    print(f"* {precision}: 411 matrices, {len(scale_keys)} scales, {payload/2**30:.2f} GiB total "
          f"including {lookup_bytes/2**30:.3f} GiB CPU input lookup.")
    weights = {}
    digest = hashlib.sha256(precision.encode())
    scales = {}
    output_pos = None
    start = last = time.monotonic()
    workers = 4 if stream.cache.safe_mode else 12
    report()
    with ExitStack() as stack:
        inputs = {path: stack.enter_context(path.open("rb", buffering=0))
                  for path in {entry.file for entry in source.values()}}
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        for index, (key, info) in enumerate(tensors.items(), 1):
            pos = file.tell()
            if key == "rope_freqs.weight":
                file.write(np.asarray(info.tensor, dtype="<f4").tobytes())
            elif key == "token_embd.weight" and precision == "NVFP4" and not tied:
                _write_input_lookup(file, decode, output_pos, output, scales["output.scale"],
                                    report if progress else None)
            elif key in scales:
                file.write(scales.pop(key).tobytes())
            else:
                entry = source[key]
                reader = inputs[entry.file]
                reader.seek(entry.offset)
                scale = np.float32(1)
                matrix = None
                name = hf_names[key]
                cached = (reuse[1].weights[name] if reuse is not None and name not in reuse[2]
                          and len(entry.shape) == 2 else None)
                if cached is not None:
                    if cached.kind != info.dtype.name or cached.length != info.nbytes:
                        raise ValueError(f"Different Trial matrix layout: {name}")
                    scale = np.float32(cached.scale)
                    if key in scale_keys:
                        scales[scale_keys[key]] = scale
                elif tied and key == "token_embd.weight":
                    # GGML GET_ROWS uses the block scales, without a global multiplier.
                    scales["token_embd.scale"] = scale
                elif key == "output.weight":
                    # Keep the tied output at unit scale and stream its rows.
                    output_pos = pos
                    scales["output.scale"] = scale
                elif key in scale_keys:
                    # Read each decoder matrix once (at most 220.5 MiB).
                    matrix = memoryview(reader.read(entry.length))
                    if matrix.nbytes != entry.length:
                        raise EOFError(f"Incomplete BF16 projection {key}")
                    scale = _weight_scale(matrix)
                    scales[scale_keys[key]] = scale
                weights[hf_names[key]] = PackedWeight(pos, info.nbytes, info.dtype.name, float(scale))
                digest.update(hf_names[key].encode())
                digest.update(scale.tobytes())
                cols = entry.shape[-1]
                remaining = math.prod(entry.shape[:-1])
                block = max(1, min(2**21 // cols, math.ceil(remaining / workers)))
                if cached is not None:
                    _copy_packed(reuse[0], file, cached, digest)
                    remaining = 0
                while remaining:
                    jobs = []
                    for _ in range(workers):
                        count = min(block, remaining)
                        if count == 0:
                            break
                        nbytes = 2 * cols * count
                        if matrix is None:
                            raw = reader.read(nbytes)
                        else:
                            raw, matrix = matrix[:nbytes], matrix[nbytes:]
                        jobs.append(pool.submit(encode, raw, count, cols, info.dtype, scale))
                        del raw
                        remaining -= count
                    for job in jobs:
                        data = job.result()
                        digest.update(data)
                        file.write(data)
                    if progress:
                        report()
                del matrix
            if file.tell() - pos != info.nbytes:
                raise IOError(f"Unexpected {precision} tensor length for {key}")
            writer.write_padding(file, info.nbytes)
            now = time.monotonic()
            if now - last >= 15 or index == len(tensors):
                print(f"* {export_name or 'Temporary'} {precision} {index}/{len(tensors)} tensors, {file.tell()/1e9:.2f} GB, {now-start:.0f}s")
                last = now
    if scales:
        raise IOError("Missing NVFP4 scale tensor data.")
    file.flush()
    if weights.keys() != {name for name in store.entries if name.startswith("model.language_model.")}:
        raise ValueError("Incomplete mapping from packed text weights to safetensors.")
    report(force=True)
    return TrialBase(precision, projections, weights, layer_bytes, lookup_bytes, digest.hexdigest())


def write_adapter(stream, names, file):
    """Export only nonzero A/B pairs from the current, unmerged trial."""
    def pairs():
        for name, key in names.items():
            module = stream.projections[name]
            yield (key, module.lora_A["default"].weight.detach(),
                   module.lora_B["default"].weight.detach(),
                   stream.store.entries[name].shape, module.scaling["default"])

    return write_adapter_pairs(pairs(), file)


def write_adapter_pairs(pairs, file):
    """Serialize either live PEFT weights or the same pairs read from a trial bank."""
    import torch
    gguf, _, state = _tools()
    writer = gguf.GGUFWriter(None, "gemma4")
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    rank = None
    for key, a, b, shape, scaling in pairs:
        if not torch.count_nonzero(b).item():
            continue
        if rank is None:
            rank = a.shape[0]
            writer.add_float32("adapter.lora.alpha", float(rank))
        if (a.shape[0] != rank or b.shape[1] != rank
                or (b.shape[0], a.shape[1]) != shape or scaling != 1):
            raise ValueError(f"Unexpected LoRA dimensions or scale for {key}")
        for suffix, tensor in (("lora_a", a), ("lora_b", b)):
            values = np.ascontiguousarray(tensor.cpu().numpy(), dtype=np.float16)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite FP16 trial adapter for {key}")
            writer.add_tensor(f"{key}.{suffix}", values)
    if rank is None:
        return False
    _attach(writer, file, state)
    writer.write_ti_data_to_file()
    writer.write_padding(file, file.tell())
    for info in writer.tensors[0].values():
        if file.write(info.tensor) != info.nbytes:
            raise IOError("Short write of a trial adapter tensor.")
        writer.write_padding(file, info.nbytes)
    file.flush()
    return True
