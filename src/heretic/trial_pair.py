# SPDX-License-Identifier: AGPL-3.0-or-later
"""The two representations of one merged trial share one evaluated, verified base."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .layer_stream import Entry
from .trial_gguf import PackedWeight, write_base

MANIFEST = "ara-weights.json"
PREFIX = "model.language_model."


class _Rows:
    """A tensor-local BF16 reader. Offsets and lengths seen by Entry are in BF16 bytes."""
    def __init__(self, file, entry):
        self.file, self.entry, self.pos = file, entry, 0

    def seek(self, offset):
        self.pos = offset - self.entry.offset
        if not 0 <= self.pos <= self.entry.length:
            raise ValueError("Read outside packed tensor")
        return offset

    def readinto(self, dest):
        dest = memoryview(dest).cast("B")
        n = min(len(dest), self.entry.length-self.pos)
        if not n:
            return 0
        p = self.entry.packed
        decode, width, size = self.entry.codec
        block = self.pos//(2*width)
        skip = self.pos % (2*width)
        blocks = (skip+n+2*width-1)//(2*width)
        self.file.seek(p.offset+block*size)
        raw = np.frombuffer(self.file.read(blocks*size), dtype=np.uint8)
        if raw.nbytes != blocks*size:
            raise EOFError("Truncated packed Trial tensor")
        if decode is None:
            values = raw.view("<f4").copy()
        else:
            values = np.empty(blocks*width, dtype=np.float32)
            decode(raw.ctypes.data, values.ctypes.data, values.size)
            if p.scale != 1:
                values *= np.float32(p.scale)
        restored = torch.from_numpy(values).bfloat16().view(torch.uint8).numpy()
        if not np.isfinite(values).all() or np.any((restored.view("<u2") & 0x7f80) == 0x7f80):
            raise ValueError("Non-finite BF16 restoration")
        dest[:n] = memoryview(restored)[skip:skip+n]
        self.pos += n
        return n

    def read(self, n):
        buf = bytearray(min(n, self.entry.length-self.pos))
        if self.readinto(buf) != len(buf):
            raise EOFError("Short BF16 read")
        return buf


@dataclass(frozen=True)
class PackedEntry(Entry):
    packed: PackedWeight
    codec: tuple = field(compare=False, repr=False)
    handle: object = field(default=None, compare=False, repr=False)

    @contextmanager
    def reader(self):
        # The temporary trial file is delete-on-close and cannot be reopened.
        with (nullcontext(self.handle) if self.handle is not None else self.file.open("rb")) as f:
            yield _Rows(f, self)


def entry_for(original, item, gg, path, size, handle=None):
    from .trial_export import _decoder

    codec = (None, 1, 4) if item.kind == "F32" else _decoder(gg, item.kind)
    count = math.prod(original.shape)
    if (original.dtype != "BF16" or count % codec[1] or count//codec[1]*codec[2] != item.length
            or item.offset < 0 or item.offset+item.length > size
            or not math.isfinite(item.scale) or item.scale <= 0):
        raise ValueError("Invalid packed tensor layout")
    return PackedEntry(path, item.offset, original.length, original.shape, original.dtype,
                       item, codec, handle)


def trial_entries(store, base, precision, expected, destination, *, gg=None):
    """Verify the same name/scale/code stream as Trial evaluation, once before writing."""
    from .trial_llama import libraries

    if not base or base[2].precision != precision or not expected or base[2].digest != expected:
        raise ValueError("선택한 Trial과 양자화 가중치의 정밀도 또는 해시가 다릅니다.")
    _, file, packed = base
    parent = Path(destination).resolve()
    while not parent.exists():
        if parent == parent.parent:
            raise FileNotFoundError(f"저장 드라이브를 찾을 수 없습니다. {parent}")
        parent = parent.parent
    required = (sum(e.length for e in store.entries.values()) +
                sum(p.length for p in packed.weights.values()) + 64*1024**2)
    free = shutil.disk_usage(parent).free
    if free < required:
        raise OSError(f"ARA BF16과 {precision} 동시 저장에 약 {required/2**30:.2f} GiB가 필요합니다. "
                      f"{parent} 여유 공간은 {free/2**30:.2f} GiB입니다.")
    if gg is None:
        _, gg = libraries()
    entries = {}
    size = os.fstat(file.fileno()).st_size
    digest = hashlib.sha256(precision.encode())
    for key, item in packed.weights.items():
        entries[key] = entry_for(store.entries[key], item, gg, Path(file.name), size, file)
        digest.update(key.encode())
        digest.update(struct.pack("<f",item.scale))
        file.seek(item.offset)
        remaining = item.length
        while remaining:
            raw = file.read(min(16*1024**2,remaining))
            if not raw:
                raise EOFError(key)
            digest.update(raw)
            remaining -= len(raw)
    if digest.hexdigest() != expected:
        raise ValueError("Trial GGUF checksum mismatch")
    store.validate_text(entries)
    return entries


def export_pair(saved, trial, base, changed, *, gg=None, progress=None):
    """Copy unchanged packed matrices verbatim. Re-encode updated matrices from the merged shards."""
    from .trial_llama import libraries

    _, source, packed = base
    if not changed <= packed.projections.keys():
        raise ValueError("Unexpected ARA projection")
    precision = packed.precision
    name = f"model-ARA-Trial-{int(trial):03d}-{precision}"
    target = saved.root/(name+".gguf")
    part = target.with_suffix(".gguf.partial")
    stream = SimpleNamespace(store=saved, layers=range(60), cache=SimpleNamespace(safe_mode=False))
    if gg is None:
        _, gg = libraries()
    print(f"* ARA · BF16 + {precision} · re-encoding {len(changed)} projections", flush=True)
    with part.open("x+b") as f:
        result = write_base(stream, gg, f, precision, export_name=name, reuse=(source, packed, changed),
                            progress=progress)
        f.flush()
        os.fsync(f.fileno())
        size = f.tell()
        f.seek(0)
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    exact = {k:asdict(v) for k,v in result.weights.items()
             if k not in changed and len(saved.entries[k].shape)==2}
    if any((record["kind"], record["length"], record["scale"]) !=
           (packed.weights[k].kind, packed.weights[k].length, packed.weights[k].scale)
           for k,record in exact.items()):
        raise ValueError("Inconsistent copied Trial weights")
    if len(exact)+len(changed) != 411:
        raise ValueError("Missing ARA matrix")
    target = part.rename(target)
    info = dict(version=1, name=target.name, trial=trial, precision=precision, sha256=sha,
                size=size, signature=saved.signature, base_sha256=packed.digest,
                merged_sha256=result.digest, repacked=sorted(changed), reused=len(exact))
    data = json.dumps(dict(info,exact=exact),sort_keys=True,separators=(",",":"),
                      allow_nan=False).encode()
    with (saved.root/MANIFEST).open("xb") as f:
        f.write(data)
    print(f"* ARA · {target.name} · {size/2**30:.2f} GiB · {len(exact)} matrices reused", flush=True)
    return dict(info,manifest_sha256=hashlib.sha256(data).hexdigest())


def paired_source(store, library):
    """Use only losslessly shared matrices. Changed matrices keep the saved BF16 result."""
    root = store.root
    path = root/MANIFEST
    if not path.is_file():
        return {}, None
    if path.resolve() != path or path.stat().st_size > 4*1024**2:
        raise ValueError("Invalid ARA manifest")
    data = path.read_bytes()
    info = json.loads(data)
    meta = json.loads((root/"layerwise-ara.json").read_bytes())
    trial = meta["trial"]
    precision = meta["refusal_precision"]
    expected = meta["export_kl"]["merged_gguf"]
    exact = info.pop("exact")
    name = f"model-ARA-Trial-{int(trial):03d}-{precision}.gguf"
    if (info["version"] != 1 or info["name"] != name or info["trial"] != trial
            or info["precision"] != precision or info["signature"] != store.signature
            or info["base_sha256"] != meta["export_kl"]["packed_text_sha256"]
            or dict(info,manifest_sha256=hashlib.sha256(data).hexdigest()) != expected):
        raise ValueError("ARA BF16과 GGUF의 Trial, 원본 또는 저장 정보가 다릅니다.")
    file = root/name
    if file.resolve() != file or file.stat().st_size != info["size"]:
        raise ValueError("Invalid paired ARA GGUF")
    print(f"GSQ · verifying ARA {precision} · {name}", flush=True)
    with file.open("rb") as source:
        if hashlib.file_digest(source,"sha256").hexdigest() != info["sha256"]:
            raise ValueError("ARA GGUF checksum mismatch")
    changed = set(info["repacked"])
    matrices = {k for k,e in store.entries.items() if k.startswith(PREFIX) and len(e.shape)==2}
    if (set(exact) != matrices-changed or not changed <= matrices or len(exact) != info["reused"]):
        raise ValueError("Inconsistent ARA matrix mapping")
    gg = library()
    entries = {k:entry_for(store.entries[k],PackedWeight(**rec),gg,file,info["size"])
               for k,rec in exact.items()}
    print(f"GSQ · ARA Trial {trial} · {len(entries)} {precision} + "
          f"{len(changed)} merged BF16 matrices", flush=True)
    return entries, info
