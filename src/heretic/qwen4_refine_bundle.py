# SPDX-License-Identifier: AGPL-3.0-or-later
"""Refine the routed experts of an existing Qwen4 W4A16 dual export.

The immutable parent is read in the existing ModelOpt layout.  Reuse the
dual exporter's serializer, GGUF converter, hash seals and transactional
publication.  No additional full-size GGUF or intermediate BF16 is needed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct

from . import disk_guard, quant_resume, qwen4_nvfp4 as nv
from .quant_refine_mix import MODES

ALLOCATOR = "qwen4-w4a16-refine-v1"
MODE = "W4A16"


def _identity(job, prior_path, prior, name):
    from .quantization import _validate_name, file_key

    _validate_name(name)
    ident = job.state["identity"]
    expected = dict(name=name, allocator=ALLOCATOR, prior=prior["id"], profile="NVFP4",
                    signature=prior["signature"], source=prior["source"])
    if (any(ident.get(k) != v for k, v in expected.items())
            or prior.get("nvfp4_mode") != MODE or job.state.get("nvfp4_mode") != MODE
            or prior.get("refine_output", "both") != "both"
            or prior_path.suffix != ".gguf" or prior_path.resolve(strict=True) != prior_path
            or file_key(prior_path) != prior["id"] or name.casefold() == prior_path.stem.casefold()):
        raise ValueError("Qwen4 W4A16 refinement source, mode or output changed")
    nv.catalog_record(prior_path, prior)


def _target(job, name):
    from .quant_locations import validate_folder
    from .quantization import destination

    if job.state.get("output_dir"):
        return validate_folder(Path(job.state["output_dir"]))
    return destination(name, "NVFP4", local=True).parent


def _check_free(target, name):
    for item in (name, name+".gguf", name+".gguf.json", "mmproj-"+name+".gguf"):
        if os.path.lexists(target/item):
            raise FileExistsError(target/item)


def _stamp(path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Unsafe Qwen4 bundle path: {path}")
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def _verify_layout(src, size, layout):
    """Compare every key, shape, dtype and offset with the BF16-derived plan."""
    with src.open("rb") as fp:
        length, = struct.unpack("<Q", fp.read(8))
        if length > 100_000_000 or length+8+size != src.stat().st_size:
            raise ValueError(f"Inconsistent Safetensors size: {src}")
        data = json.loads(fp.read(length))
    data.pop("__metadata__", None)
    if (data.keys() != layout.keys() or any(
            info["dtype"] != data[k]["dtype"] or info["shape"] != tuple(data[k]["shape"])
            or info["data_offsets"] != data[k]["data_offsets"] for k, info in layout.items())):
        raise ValueError(f"NVFP4 shard differs from BF16 source layout: {src}")


def _verify_inputs(src, prior, cfg, info):
    from .quant_portable_serving import _fingerprint
    from .quantization import tokenizer_hash

    folder = src.with_suffix("")
    if folder.resolve(strict=True) != folder or not folder.is_dir():
        raise ValueError("Missing or linked Qwen4 Safetensors folder")
    config, hf = nv.configs(cfg, MODE)
    for key, expected in (("config.json", config), ("hf_quant_config.json", hf)):
        _stamp(folder/key)
        if json.loads((folder/key).read_bytes()) != expected:
            raise ValueError(f"Qwen4 W4A16 settings mismatch: {key}")
    compat = folder/"tokenizer-compat"
    if (compat.resolve(strict=True) != compat or _fingerprint(compat) != prior["chat_tokenizer"]
            or tokenizer_hash(folder) != prior["tokenizer"]):
        raise ValueError("Qwen4 W4A16 tokenizer mismatch")

    _, layouts, size = info
    index = folder/"model.safetensors.index.json"
    _stamp(index)
    weight_map = {}
    shards = []
    for i, (layout, nbytes) in enumerate(layouts, 1):
        path = folder/f"model-{i:05d}-of-{len(layouts):05d}.safetensors"
        _stamp(path)
        _verify_layout(path, nbytes, layout)
        weight_map.update(dict.fromkeys(layout, path.name))
        shards.append(path)
    if (size != prior["safetensors_bytes"]
            or json.loads(index.read_bytes()) != dict(metadata={"total_size": size}, weight_map=weight_map)):
        raise ValueError("Invalid Qwen4 W4A16 weight index")

    stamps = {}
    paths = [src, src.with_name("mmproj-"+src.name), *shards]
    for i, path in enumerate(paths, 1):
        disk_guard.check()
        stamp = _stamp(path)
        row = prior["files"][path.name]
        print(f"Refine · SHA-256 {i}/{len(paths)} · {path.name}", flush=True)
        if (row["bytes"] != stamp[0] or nv.digest(path) != row["sha256"]
                or _stamp(path) != stamp):
            raise ValueError(f"Qwen4 W4A16 source checksum mismatch: {path}")
        stamps[path] = stamp
        quant_resume.progress(phase="Prep", done=i, total=len(paths))
    return stamps


def prepare(job, prior_path, prior, name, *, scratch_bytes=0, store=None):
    """Validate the full parent and reserve only the selected output formats."""
    from . import qwen4_gguf

    _identity(job, prior_path, prior, name)
    if job.state.get("publish_nvfp4"):
        return
    if store is None:
        from .layer_stream import Checkpoint
        store = Checkpoint(nv.ROOT/prior["source"])
    if store.signature != prior["signature"]:
        raise ValueError("BF16 checkpoint differs from W4A16 source")
    cfg = json.loads((store.root/"config.json").read_bytes())
    if not nv.supported(cfg):
        raise ValueError("Expected Qwen4-35B-A3B BF16")
    info = nv._layout(store, cfg, job, name, extra_bytes=max(0, int(scratch_bytes)))
    _check_free(_target(job, name), name)
    if job.state.get("refine_output", "both") != "safetensors":
        qwen4_gguf.converter()
    stamps = _verify_inputs(prior_path, prior, cfg, info)
    job._nvfp4_bundle = (store, cfg, info, stamps)
    job.save(ple_scale=prior["ple_scale"])


def _batch(expert_fn, i, proj, start, stop, rows, cols):
    import torch

    count = stop-start
    codes, scales, global_ = expert_fn(i, proj.removesuffix("_proj"), start, stop)
    for t, dtype, shape in (
        (codes, torch.uint8, (count, rows, cols//2)),
        (scales, torch.float8_e4m3fn, (count, rows, cols//16)),
        (global_, torch.float32, (count,)),
    ):
        if t.device.type != "cpu" or t.dtype != dtype or tuple(t.shape) != shape:
            raise ValueError(f"Invalid packed expert batch {i}/{proj}/{start}")
    if (not torch.isfinite(global_).all() or (global_ <= 0).any()
            or scales.view(torch.uint8).numpy().max() > 126):
        raise ValueError(f"Invalid expert scales {i}/{proj}/{start}")
    return codes, scales, global_


class _Refined:
    allocator = ALLOCATOR

    def __init__(self, folder, expert_fn, details):
        self.folder = folder
        self.expert_fn = expert_fn
        self.metadata = {k: details[k] for k in ("quality_mode", "quality", "refinement")}

    def batch(self, i, proj, start, stop, rows, cols):
        return _batch(self.expert_fn, i, proj, start, stop, rows, cols)

    def write_shard(self, file, group, layout, progress):
        """Stream the corrected prefix, then transfer the untouched tail verbatim."""
        from safetensors import safe_open
        from .qwen4_pack import CHUNK, PROJS, experts, raw

        parent = self.folder/file.name
        with parent.open("rb") as src, file.open("wb") as dst:
            prefix = src.read(8)
            length, = struct.unpack("<Q", prefix)
            dst.write(prefix)
            dst.write(src.read(length))
            origin = dst.tell()
            # The same plan and offsets were checked in prepare(). The dual
            # exporter writes all decoder experts before any copied tensors.
            for _, entry, op, i in group:
                if op in ("copy", "ple"):
                    if op == "ple":
                        progress()
                    continue
                n, rows, cols = entry.shape
                names = PROJS[:2] if op == "gate_up_proj" else PROJS[2:]
                rows //= len(names)
                first = f"{experts(i)}.0.{names[0]}.weight"
                if dst.tell()-origin != layout[first]["data_offsets"][0]:
                    raise ValueError("Unexpected NVFP4 expert offset")
                for start in range(0, n, 16):
                    disk_guard.check(file.parent)
                    stop = min(n, start+16)
                    parts = [self.batch(i, p, start, stop, rows, cols) for p in names]
                    for j in range(stop-start):
                        for w, s, g in parts:
                            for tensor in (w[j], s[j], g[j]):
                                dst.write(raw(tensor))
                            dst.write(struct.pack("<f", 1.))  # W4A16 has no static input scale.
                end = f"{experts(i)}.{n-1}.{names[-1]}.input_scale"
                if dst.tell()-origin != layout[end]["data_offsets"][1]:
                    raise ValueError("Incomplete NVFP4 expert batch")
                progress()
            src.seek(dst.tell())
            while block := src.read(CHUNK):
                disk_guard.check(file.parent)
                dst.write(block)
            if dst.tell() != parent.stat().st_size:
                raise ValueError(f"Truncated W4A16 output {file}")
            dst.flush()
            os.fsync(dst.fileno())
        with safe_open(file, framework="pt", device="cpu") as f:
            if set(f.keys()) != layout.keys():
                raise ValueError(f"Invalid W4A16 output {file}")


def publish(job, prior_path, prior, name, expert_fn, details):
    """Publish under a separate name. A sealed job resumes at the rename boundary."""
    _identity(job, prior_path, prior, name)
    target = _target(job, name)
    target.mkdir(exist_ok=True, parents=True)
    if not job.state.get("publish_nvfp4"):
        import torch

        _check_free(target, name)
        store, cfg, info, stamps = job._nvfp4_bundle
        if any(_stamp(p) != s for p, s in stamps.items()):
            raise ValueError("W4A16 input changed during refinement")
        mode = details["quality_mode"]
        if (mode not in MODES or mode != job.state["args"][1]
                or details["refinement"]["previous_id"] != prior["id"]):
            raise ValueError("W4A16 refinement metadata does not match its parent")
        writer = _Refined(prior_path.with_suffix(""), expert_fn, details)
        if job.state.get("refine_output") == "gguf":
            # Only routed experts change. Reuse parent tensors and tokenizer
            # in place without creating an intermediate Safetensors bundle.
            record = {k: prior[k] for k in ("model", "profile", "recipe", "exporter", "source",
                      "signature", "gsq_rco", "calibration", "ple_scale", "nvfp4_mode",
                      "nvfp4_runtime", "weights") if k in prior}
            record.update(writer.metadata, refine_output="gguf", safetensors_directory=None)
            nv._write_ggufs(job, name, writer.folder, record, {}, expert_batch=writer.batch)
        else:
            nv._bundle(store, cfg, job, writer.folder, name, torch.device("cpu"), None,
                       layout_info=info, refined=writer)
    output = job.state.get("refine_output", "both")
    expected = {name} if output != "gguf" else set()
    if output != "safetensors":
        expected.update((name+".gguf", name+".gguf.json", "mmproj-"+name+".gguf"))
    if set(job.state["publish_nvfp4"]) != expected:
        raise ValueError("W4A16 output files differ from the saved selection")
    return nv._publish(job, target)
