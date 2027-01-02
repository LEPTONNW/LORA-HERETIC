# SPDX-License-Identifier: AGPL-3.0-or-later
"""Page ModelOpt expert bytes without re-quantizing the starting checkpoint."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os

import torch

from . import disk_guard, qwen4_hessian
from .qwen4_pack import experts, raw, F8
from .quant_sampling import host_room

PROJECTIONS = ("gate", "up", "down")


@dataclass(frozen=True)
class Shape:
    layers: int
    experts: int
    hidden: int
    inter: int

    @classmethod
    def from_config(cls, cfg):
        return cls(*(cfg[k] for k in ("num_hidden_layers", "num_experts",
                                      "hidden_size", "moe_intermediate_size")))

    @property
    def size(self):
        # The two FP32 scalars are weight_scale_2 and input_scale.
        return self.hidden * self.inter * 9 // 16 + 8

    @property
    def layer_bytes(self):
        return self.size * self.experts * 3

    @property
    def total(self):
        return self.layer_bytes * self.layers

    def views(self, page, index):
        rows, cols = self.inter, self.hidden
        if index == 2:
            rows, cols = cols, rows
            block = page[2*self.experts:]
        else:
            block = page[index:2*self.experts:2]
        e = self.experts
        n = rows * cols // 2
        return (block[:, :n].view(e, rows, cols//2),
                block[:, n:-8].view(F8).view(e, rows, cols//16),
                block[:, -8:-4].view(torch.float32).flatten())


@dataclass(slots=True)
class _Decoder:
    """Own one device page for the lifetime of a single student layer.

    A class defined inside decoder() captures the CUDA page in a method
    closure. The class's MRO cycle then pins it until cyclic GC runs.
    Instance fields release the page immediately when the layer exits.
    """
    shape: Shape
    prefix: str
    page: torch.Tensor
    gains: torch.Tensor

    def __call__(self, key, w):
        return None

    def load_complete(self, key, dims, device, dtype):
        if not key.startswith(self.prefix):
            return None
        suffix = key[len(self.prefix):]
        if suffix not in ("gate_up_proj", "down_proj") or dtype != torch.bfloat16:
            raise ValueError(f"Unexpected expert tensor {key}")
        parts = []
        for i in ((0,1) if suffix == "gate_up_proj" else (2,)):
            w, s, g = self.shape.views(self.page, i)
            parts.append(qwen4_hessian.unpack(w, s, g*self.gains[i].detach()))
        return torch.cat(parts, dim=1) if len(parts)==2 else parts[0]


class Experts:
    """Read the sealed parent or one of two alternating, read-only code slots."""

    def __init__(self, folder, shape, job):
        self.shape, self.job = shape, job
        self.files = []
        self.cache = {}
        self.headers = {}
        index = json.loads((folder / "model.safetensors.index.json").read_bytes())["weight_map"]
        for i in range(shape.layers):
            prefix = experts(i)
            key = prefix + ".0.gate_proj.weight"
            path = folder / index[key]
            if path.parent != folder or path.resolve() != path:
                raise ValueError("Invalid expert shard path")
            if path not in self.headers:
                with path.open("rb") as fp:
                    length = int.from_bytes(fp.read(8), "little")
                    if not 0 < length <= 100_000_000:
                        raise ValueError("Invalid expert shard header")
                    self.headers[path] = length+8, json.loads(fp.read(length))
            pos, meta = self.headers[path]
            first = meta[key]["data_offsets"][0]
            # Require the fused gate/up and separate down layout used by write_shard.
            for proj, label in enumerate(PROJECTIONS):
                for j in range(shape.experts):
                    k = f"{prefix}.{j}.{label}_proj"
                    off = first + (2*j+proj if proj < 2 else 2*shape.experts+j) * shape.size
                    if (meta[k+".weight"]["data_offsets"][0] != off or
                            meta[k+".input_scale"]["data_offsets"][1] != off+shape.size):
                        raise ValueError(f"Unexpected expert packing {k}")
            self.files.append((path, pos + first))
        del self.headers
        self.cache_limit = shape.layers if host_room(82) > shape.total + (8 << 30) else 1

    def page(self, layer, slot):
        if not 0 <= layer < self.shape.layers or slot not in (None, "a", "b"):
            raise ValueError("Invalid W4A16 page")
        key = (layer, slot)
        if key not in self.cache:
            if len(self.cache) >= self.cache_limit or (len(self.cache) and host_room(90) < 2 << 30):
                self.cache.clear()
            path, offset = (self.files[layer] if slot is None else
                            (self.job.path(slot+".part"), layer*self.shape.layer_bytes))
            block = torch.empty((3*self.shape.experts, self.shape.size), dtype=torch.uint8)
            with path.open("rb", buffering=0) as fp:
                fp.seek(offset)
                if fp.readinto(raw(block)) != self.shape.layer_bytes:
                    raise EOFError(path)
            self.cache[key] = block
        return self.cache[key]

    def export(self, slot, gains):
        def read(layer, proj, start, stop):
            i = PROJECTIONS.index(proj)
            codes, scales, multiplier = self.shape.views(self.page(layer,slot), i)
            s = slice(start, stop)
            return (codes[s].contiguous(), scales[s].contiguous(),
                    (multiplier[s] * gains[layer,i,s]).contiguous())
        return read

    def decoder(self, layer, slot, gains):
        """Skip original 3D tensors when paging student weights."""
        page = self.page(layer, slot).to(gains.device)
        return _Decoder(self.shape, experts(layer)+".", page, gains)

    def search(self, layer, block, grams, slot, out, gains):
        # Block still holds the teacher's original BF16 expert tensors.
        if out not in ("a","b") or out == slot:
            raise ValueError("Cannot overwrite the current W4A16 candidate")
        disk_guard.check(self.job.folder)
        page = self.page(layer,slot).to(gains.device,copy=True)
        original = (*block.mlp.experts.gate_up_proj.chunk(2, dim=1), block.mlp.experts.down_proj)
        changes = torch.zeros(2, device=gains.device, dtype=torch.long)
        for i, w in enumerate(original):
            p,s,g = self.shape.views(page, i)
            gram = grams[int(i==2)]
            for j in range(0, self.shape.experts, 8):
                sl = slice(j, j+8)
                codes, scales = qwen4_hessian.optimize(w[sl],p[sl],s[sl],g[sl]*gains[i,sl],gram[sl])
                diff = codes ^ p[sl]
                changes[0] += (diff & 15).count_nonzero() + (diff >> 4).count_nonzero()
                changes[1] += (s[sl].view(torch.uint8) != scales.view(torch.uint8)).sum()
                p[sl].copy_(codes)
                s[sl].copy_(scales)
        payload = raw(page.cpu())
        with self.job.path(out+".part").open("r+b" if layer else "wb") as fp:
            fp.seek(layer*self.shape.layer_bytes)
            if fp.write(payload) != len(payload):
                raise OSError("Short W4A16 checkpoint write")
            fp.flush()
            os.fsync(fp.fileno())
        self.cache.pop((layer,out),None)
        return dict(sha256=hashlib.sha256(payload).hexdigest(), codes=int(changes[0]),
                    scales=int(changes[1]))

    def verify(self, slot, seals):
        if slot not in ("a","b") or not 1 <= len(seals) <= self.shape.layers:
            raise ValueError("Invalid W4A16 checkpoint")
        with self.job.path(slot+".part").open("rb") as fp:
            for record in seals:
                digest = hashlib.sha256()
                left = self.shape.layer_bytes
                while left:
                    chunk = fp.read(min(left, 16<<20))
                    if not chunk:
                        raise EOFError("Incomplete W4A16 code slot")
                    digest.update(chunk)
                    left -= len(chunk)
                if digest.hexdigest() != record["sha256"]:
                    raise ValueError("W4A16 code slot checksum mismatch")
