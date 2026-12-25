# SPDX-License-Identifier: AGPL-3.0-or-later
"""Restore the actual GGML text weights, merge one trial, and measure the saved model."""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import math
import shutil
import struct
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .layer_stream import Checkpoint, Entry
from .plugin import Context
from .trial_gguf import PROJECT
from .utils import print


@dataclass(frozen=True)
class _RestoredEntry(Entry):
    # Windows delete-on-close handles cannot be reopened like ordinary paths.
    handle: object = field(compare=False, repr=False)

    def reader(self):
        return nullcontext(self.handle)


def _decoder(gg, kind):
    symbol, block, size = {
        "Q8_0": ("q8_0", 32, 34),
        "Q6_K": ("q6_K", 256, 210),
        "Q4_K": ("q4_K", 256, 144),
        "Q5_K": ("q5_K", 256, 176),
        "NVFP4": ("nvfp4", 64, 36),
    }[kind]
    fn = getattr(gg, "dequantize_row_" + symbol)
    fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int64]
    fn.restype = None
    return fn, block, size


def _unpack(gg, source, item, entry, dest, digest):
    """Read whole GGML blocks in bounded chunks. Keep the NVFP4 matrix scale."""
    total = math.prod(entry.shape)
    if item.kind == "F32":
        decode, block, size = None, 1, 4
    else:
        decode, block, size = _decoder(gg, item.kind)
    if entry.dtype != "BF16" or total % block or total // block * size != item.length:
        raise ValueError(f"Unexpected {item.kind} payload for shape {entry.shape}.")
    source.seek(item.offset)
    step = 2**21
    for start in range(0, total, step):
        count = min(step, total - start)
        length = count // block * size
        raw = np.frombuffer(source.read(length), dtype=np.uint8)
        if raw.nbytes != length:
            raise EOFError("Truncated trial GGUF tensor.")
        digest.update(raw)
        if decode is None:
            values = raw.view("<f4").copy()
        else:
            values = np.empty(count, dtype="<f4")
            decode(raw.ctypes.data, values.ctypes.data, count)
            if item.scale != 1:
                values *= np.float32(item.scale)
        restored = torch.from_numpy(values).to(torch.bfloat16)
        if not torch.isfinite(restored).all():
            raise ValueError("Non-finite weight in the restored model.")
        if dest.write(restored.view(torch.uint8).numpy()) != count * 2:
            raise IOError("Short write of restored BF16 weights.")


def _restore(model, base, dest):
    from .trial_llama import libraries

    _, gg = libraries()
    _, source, packed = base
    if packed.precision != model.settings.trial_format:
        raise ValueError("Cannot restore a different trial format.")
    originals = model.layer_stream.store.entries
    header = {"__metadata__": {"format": "pt", "source_precision": packed.precision}}
    offset = 0
    for name in packed.weights:
        e = originals[name]
        header[name] = dict(dtype="BF16", shape=e.shape, data_offsets=[offset, offset + e.length])
        offset += e.length
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    if shutil.disk_usage(PROJECT).free < 8 + len(data) + offset:
        raise OSError(f"임시 텍스트 safetensors를 만들려면 {offset/2**30:.2f} GiB가 필요합니다.")
    print(f"* {packed.precision} → BF16 safetensors ({offset/2**30:.2f} GiB)")
    dest.write(struct.pack("<Q", len(data)))
    dest.write(data)
    entries = {}
    digest = hashlib.sha256(packed.precision.encode())
    last = time.monotonic()
    for index, (name, item) in enumerate(packed.weights.items(), 1):
        e = originals[name]
        start = dest.tell()
        digest.update(name.encode())
        digest.update(struct.pack("<f", item.scale))
        _unpack(gg, source, item, e, dest, digest)
        if dest.tell() != start + e.length:
            raise IOError(f"Incorrect restored tensor length for {name}.")
        entries[name] = _RestoredEntry(Path(dest.name), start, e.length, e.shape, "BF16", dest)
        if time.monotonic() - last > 15 or index == len(packed.weights):
            print(f"* Restored {index}/{len(packed.weights)} text tensors.")
            last = time.monotonic()
    if digest.hexdigest() != packed.digest:
        raise IOError("복원에 사용한 가중치가 Trial 평가용 GGUF와 다릅니다.")
    dest.flush()
    model.layer_stream.store.validate_text(entries)
    return entries


@contextmanager
def restored_text(model, base):
    precision = model.settings.trial_format
    with NamedTemporaryFile(
        dir=PROJECT, prefix=f".heretic-{precision}-", suffix=".safetensors", delete=True
    ) as temp:
        yield _restore(model, base, temp)


def _measure(evaluator, entries, label):
    model = evaluator.model
    stream = model.layer_stream
    print(f"* KL 측정  BF16 원본 → {label}")
    # Both the pre-merge snapshot and the merged disk shards are standalone.
    # Applying the live adapter here would double-count the chosen trial.
    with stream.text_weights(entries), model.model.disable_adapter():
        score = evaluator.layerwise_kl().scorer.get_score(Context(settings=model.settings, model=model))
    if not math.isfinite(score.value):
        raise ValueError("Non-finite KL divergence on the exported weights.")
    print(f"* KL(BF16 원본 || {label}) = {score.value:.8f} nats")
    return score.value


def save_trial(evaluator, trial, destination, trial_base, digest):
    from .disk_guard import check
    check(destination)
    model = evaluator.model
    stream = model.layer_stream
    precision = model.settings.trial_format or "BF16"
    text_entries = None
    if precision != "BF16":
        from .trial_pair import trial_entries

        text_entries = trial_entries(stream.store, trial_base, precision, digest, destination)
    elif trial_base is not None or digest is not None:
        raise ValueError("BF16 export cannot use a quantized Trial base")
    kl = evaluator.layerwise_kl()
    trial_score = next(
        score["score"]["value"] for score in trial.user_attrs["scores"] if score["name"] == kl.name
    )
    stream.save_merged(
        destination, model.settings.max_shard_size, precision=precision, text_entries=text_entries,
    )
    # A stopped KL pass should still leave the tokenizer and processor alongside the shards.
    model.tokenizer.save_pretrained(destination)
    if model.processor is not None:
        model.processor.save_pretrained(destination)
    saved = Checkpoint(Path(destination))
    if saved.entries.keys() != stream.store.entries.keys():
        raise ValueError("Saved model does not contain the complete source tensor set.")
    pair = None
    if text_entries is not None:
        from .trial_pair import export_pair

        changed = {k for k, mod in stream.projections.items()
                   if torch.count_nonzero(mod.lora_B["default"].weight.detach()).item()}
        pair = export_pair(saved, trial.user_attrs["index"], trial_base, changed)
    merged = {name: e for name, e in saved.entries.items() if name.startswith("model.language_model.")}
    if saved.qwen4 and "lm_head.weight" in saved.entries:
        merged["lm_head.weight"] = saved.entries["lm_head.weight"]
    base_kl = 0.0 if text_entries is None else _measure(evaluator, text_entries, precision + " 복원본")
    final_kl = _measure(evaluator, merged, precision + " 병합본")
    stats = {
        "trial": trial.user_attrs["index"],
        "base_precision": precision,
        "text_storage_dtype": "BF16",
        "packed_text_sha256": digest,
        "merged_gguf": pair,
        "reference": "original BF16",
        "metric": "mean first-token KL(reference || candidate), nats",
        "prompts": kl.scorer.settings.model_dump(mode="json")["prompts"],
        "prompt_count": len(kl.scorer.prompts),
        "original_to_base": base_kl,
        "original_to_bf16_trial": trial_score,
        "original_to_saved": final_kl,
        "saved_minus_bf16_trial": final_kl - trial_score,
        "saved_minus_base": final_kl - base_kl,
    }
    with (Path(destination) / "kl-divergence.json").open("x", encoding="utf8") as out:
        json.dump(stats, out, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"* BF16 Trial KL {trial_score:.8f} → 저장본 KL {final_kl:.8f} "
          f"(차이 {final_kl - trial_score:+.8f} nats)")
    return stats
