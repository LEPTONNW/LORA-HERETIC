# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stream packed Qwen4 BF16 experts and the paged n-gram table to ModelOpt-layout shards."""
import json
import math
import struct

import torch

from . import disk_guard, quant_resume
from .layer_stream import CHUNK

BASE = "model.language_model"
PLE = BASE + ".layers.1.ple.ple_embedding.ngram_embedding"
PROJS = ("gate_proj", "up_proj", "down_proj")
SIZES = {"BF16": 2, "I64": 8, "U8": 1, "F8_E4M3": 1, "F32": 4}
F8 = torch.float8_e4m3fn


def experts(i):
    return f"{BASE}.layers.{i}.mlp.experts"


def plan(entries, text):
    """One FP8 table shard, then three shards of intact tensors and expert groups."""
    n, h, d = (text[k] for k in ("num_experts", "hidden_size", "moe_intermediate_size"))
    if d % 64 or h % 64:
        raise ValueError("Qwen4 GGUF requires complete 64-value superblocks.")
    groups = [[] for _ in range(4)]
    pending = dict(entries)
    for part in range(text["split_ngram_parts"]):
        key = f"{PLE}.shard_{part}.weight"
        e = pending.pop(key)
        if e.dtype != "BF16" or len(e.shape) != 2 or (groups[0] and e.shape != groups[0][0][1].shape):
            raise ValueError(key)
        groups[0].append((key, e, "ple", None))
    for i in range(text["num_hidden_layers"]):
        for op, shape in (("gate_up_proj", (n, 2*d, h)), ("down_proj", (n, h, d))):
            key = f"{experts(i)}.{op}"
            e = pending.pop(key)
            if e.dtype != "BF16" or e.shape != shape:
                raise ValueError(f"Unexpected packed BF16 experts: {key} {e.shape} {e.dtype}")
            groups[1+i*3//text["num_hidden_layers"]].append((key, e, op, i))
    for key, e in sorted(pending.items()):
        if e.dtype not in ("BF16", "I64") or key.startswith(PLE+".") or (
                key.startswith(BASE+".layers.") and ".mlp.experts." in key):
            raise ValueError(f"Unexpected source tensor: {key} {e.dtype}")
        groups[-1].append((key, e, "copy", None))
    return [group for group in groups if group]


def specs(group):
    if group[0][2] == "ple":
        yield PLE+".weight_scale", "F32", (1,)
    for key, e, op, i in group:
        if op in ("ple", "copy"):
            yield key, "F8_E4M3" if op == "ple" else e.dtype, e.shape
            continue
        n, rows, cols = e.shape
        names = PROJS[:2] if op == "gate_up_proj" else PROJS[2:]
        rows //= len(names)
        for j in range(n):
            for proj in names:
                p = f"{experts(i)}.{j}.{proj}"
                yield p+".weight", "U8", (rows, cols//2)
                yield p+".weight_scale", "F8_E4M3", (rows, cols//16)
                yield p+".weight_scale_2", "F32", ()
                yield p+".input_scale", "F32", ()


def header(group):
    output, pos = {}, 0
    for key, dtype, shape in specs(group):
        end = pos + math.prod(shape)*SIZES[dtype]
        if key in output:
            raise ValueError(key)
        output[key] = dict(dtype=dtype, shape=shape, data_offsets=[pos, end])
        pos = end
    return output, pos


def pack(values):
    """Per-expert global scale, per 16 weights E4M3 scale, low nibble first, ties to even."""
    x = values.float()
    blocks = x.unflatten(-1, (-1, 16))
    peak = blocks.abs().amax(-1)
    amax = peak.amax((1, 2))
    if not torch.isfinite(amax).all():
        raise ValueError("Non-finite expert weight")
    scale = torch.where(amax > 0, amax / (6*448), 1.).clamp_min(torch.finfo(torch.float32).tiny)
    local = (peak / (6*scale[:, None, None])).clamp_max(448).to(F8)
    divisor = local.float() * scale[:, None, None]
    z = blocks / torch.where(divisor > 0, divisor, 1.)[..., None]
    mag = z.abs()
    edges = x.new_tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
    idx = torch.bucketize(mag, edges, out_int32=True).to(torch.uint8)
    idx += ((mag == .75) | (mag == 1.75) | (mag == 3.5)).to(torch.uint8)
    idx |= (z < 0).to(torch.uint8) << 3
    idx = idx.flatten(-2)
    return (idx[..., ::2] | (idx[..., 1::2] << 4)).cpu(), local.cpu(), scale.cpu()


def raw(tensor):
    return memoryview(tensor.contiguous().reshape(-1).view(torch.uint8).numpy())


def table_scale(group, device, buf, total=None):
    peak = torch.zeros((), device=device)
    for idx, (_, e, _, _) in enumerate(group, 1):
        disk_guard.check()
        peak = torch.maximum(peak, e.load(device, torch.bfloat16, buf).abs().amax().float())
        if total is not None:
            quant_resume.progress(phase="Encode", done=idx, total=total)
    value = peak.item()
    if not math.isfinite(value):
        raise ValueError("Non-finite n-gram table")
    return value / 448 if value else 1.


def write_shard(path, group, layout, device, inputs, ple_scale, progress):
    from safetensors import safe_open

    meta = json.dumps({"__metadata__": {"format": "pt"}, **layout}, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 8)
    buf = bytearray(CHUNK)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(meta)))
        f.write(meta)
        origin = f.tell()
        if group[0][2] == "ple":
            f.write(raw(torch.tensor([ple_scale], dtype=torch.float32)))
        for key, e, op, i in group:
            disk_guard.check(path.parent)
            if op == "copy":
                with e.reader() as src:
                    src.seek(e.offset)
                    left = e.length
                    while left:
                        view = memoryview(buf)[:min(left, CHUNK)]
                        count = src.readinto(view)
                        if not count:
                            raise EOFError(key)
                        f.write(view[:count])
                        left -= count
            elif op == "ple":
                t = e.load(device, torch.bfloat16, buf)
                for tile in t.split(65536):
                    f.write(raw((tile.float()/ple_scale).clamp(-448, 448).to(F8).cpu()))
                del t, tile
                progress()
            else:
                matrix = e.load(device, torch.bfloat16, buf)
                count = 2 if op == "gate_up_proj" else 1
                act = torch.tensor(inputs[i][0 if op == "gate_up_proj" else 1], dtype=torch.float32)
                for batch in matrix.split(8):
                    data, blocks, globals_ = pack(batch)
                    for j in range(len(batch)):
                        for w, s in zip(data[j].chunk(count), blocks[j].chunk(count), strict=True):
                            for value in (w, s, globals_[j], act):
                                f.write(raw(value))
                del matrix, batch
                progress()
            if op in ("copy", "ple") and f.tell()-origin != layout[key]["data_offsets"][1]:
                raise ValueError(f"Invalid payload size at {key}")
        if f.tell()-origin != next(reversed(layout.values()))["data_offsets"][1]:
            raise ValueError(f"Incomplete NVFP4 shard: {path}")
    with safe_open(path, framework="pt", device="cpu") as f:
        if set(f.keys()) != layout.keys():
            raise ValueError(f"Invalid NVFP4 shard: {path}")
