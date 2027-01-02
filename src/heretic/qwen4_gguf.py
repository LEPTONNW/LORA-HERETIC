# SPDX-License-Identifier: AGPL-3.0-or-later
"""Repack the exported ModelOpt layout with the bundled b12977 Qwen4 converter."""
import gc
import json
import sys

import numpy as np
from safetensors import safe_open

from . import disk_guard, nvfp4_modes, quant_resume
from .project_paths import QUANT_TOOLS
from .qwen4_pack import PROJS, experts


def converter():
    base = QUANT_TOOLS / "llama.cpp-b12977"
    for path in (base, base/"gguf-py"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import gguf
    from conversion.qwen4exp import Qwen4ExpTextModel, Qwen4ExpVisionModel

    if not hasattr(gguf, "LazyChunkedTensor") or not hasattr(Qwen4ExpTextModel, "_nvfp4_pack"):
        raise RuntimeError("Qwen4 NVFP4 requires the bundled llama.cpp b12977 converter")
    return gguf, Qwen4ExpTextModel, Qwen4ExpVisionModel


def _expert_tensors(model, gguf, folder, text, mode, *, expert_batch=None, output_dir=None):
    # Keep only scalar metadata and loaders until GGUFWriter requests the bytes.
    # The standard converter otherwise retains all 120 packed expert stacks.
    index = json.loads((folder/"model.safetensors.index.json").read_bytes())["weight_map"]
    n = text["num_experts"]
    total = text["num_hidden_layers"]*len(PROJS)

    if expert_batch is not None and mode != "W4A16":
        raise ValueError("Direct expert export requires W4A16")

    def batches(layer, proj, rows, half):
        for start in range(0, n, 16):
            disk_guard.check(output_dir or folder)
            yield expert_batch(layer, proj, start, min(n, start+16), rows, half*2)

    def loader(file, keys, step, layer, proj, rows, half, globals_):
        def load():
            disk_guard.check(output_dir or folder)
            if expert_batch is None:
                with safe_open(file, framework="pt", device="cpu") as src:
                    parts = [model._nvfp4_pack(src.get_tensor(k+".weight"),
                                              src.get_tensor(k+".weight_scale"))[0] for k in keys]
            else:
                parts = []
                for codes, scales, g in batches(layer, proj, rows, half):
                    if not np.array_equal(g.numpy(), globals_[len(parts):len(parts)+len(g)]):
                        raise ValueError("Expert scales changed during GGUF export")
                    parts.extend(model._nvfp4_pack(c, s)[0] for c, s in zip(codes, scales, strict=True))
            quant_resume.progress(phase="Verify", done=step, total=total+2)
            if step % 3 == 0:
                print(f"GGUF · NVFP4 repack {step//3}/{total//3}", flush=True)
            return np.stack(parts)
        return load

    for i in range(text["num_hidden_layers"]):
        for p, proj in enumerate(PROJS):
            keys = [f"{experts(i)}.{j}.{proj}" for j in range(n)]
            files = {index[k+".weight"] for k in keys}
            if len(files) != 1:
                raise ValueError("Split NVFP4 expert group")
            file = folder / files.pop()
            ggname = model.map_tensor_name(f"model.layers.{i}.mlp.experts.{proj}.weight")
            with safe_open(file, framework="pt", device="cpu") as src:
                rows, half = src.get_slice(keys[0]+".weight").get_shape()
                if expert_batch is None:
                    scales = {suffix: np.array([src.get_tensor(k+suffix).item() for k in keys], dtype=np.float32)
                              for suffix in (".weight_scale_2", ".input_scale")}
            if expert_batch is not None:
                # GGUF writes scalar scales separately from the lazy stacks.
                # Copy just those scalars, never retain references to expert pages.
                values = np.concatenate([g.numpy().copy() for _, _, g in batches(i, proj, rows, half)])
                scales = {".weight_scale_2": values, ".input_scale": np.ones(n, dtype=np.float32)}
            for key in keys:
                for suffix in (".weight", ".weight_scale", *scales):
                    model.model_tensors.pop(model._source_tensor_names[key+suffix])
            load = loader(file, keys, i*3+p+1, i, proj, rows, half, scales[".weight_scale_2"])
            stack = gguf.LazyChunkedTensor([load],
                                           shape=(n, rows, half//32*36), dtype=np.uint8)
            model.gguf_writer.add_tensor(ggname, stack, raw_dtype=gguf.GGMLQuantizationType.NVFP4)
            if mode != "W4A4":
                # b12977 maps false to Q8. The separate mode key preserves the
                # requested 16-bit policy for runtimes that implement it.
                model._prec_a4[ggname] = False
            for suffix, values in scales.items():
                if not np.all(np.isfinite(values) & (values > 0)):
                    raise ValueError(f"Invalid scales {ggname} {suffix}")
                name = ggname.removesuffix(".weight")+(".scale" if suffix == ".weight_scale_2" else suffix)
                model.gguf_writer.add_tensor(name, values)


def convert(folder, path, name, vision, *, expert_batch=None):
    gguf, Text, Vision = converter()
    cfg = json.loads((folder/"config.json").read_bytes())
    mode = nvfp4_modes.validate("NVFP4", cfg.get("nvfp4_mode"))
    text = cfg["text_config"]
    if vision:
        model = Vision(folder, gguf.LlamaFileType.MOSTLY_BF16, path, hparams=cfg, model_name=name)
    else:
        class StreamText(Text):
            model_arch = Text.model_arch

            def _generate_nvfp4_tensors(self):
                _expert_tensors(self, gguf, folder, text, mode or "W4A4",
                                expert_batch=expert_batch, output_dir=path.parent)

        model = StreamText(folder, gguf.LlamaFileType.GUESSED, path, hparams=cfg, model_name=name)
        model.ftype = gguf.LlamaFileType.MOSTLY_BF16
        # b12977 interprets any explicit rope_type as a scaling algorithm.
        # Default Qwen4 uses unscaled RoPE. Preserve theta and all mRoPE sections.
        rope = model.rope_parameters
        if rope.get("rope_type") == "default" and "factor" not in rope:
            model.rope_parameters = {k: v for k, v in rope.items() if k != "rope_type"}
    writer = model.gguf_writer
    try:
        model.prepare_tensors()
        model.prepare_metadata(vocab_only=False)
        if not vision:
            nvfp4_modes.write_mode(writer, mode)
        writer.write_header_to_file(path=path)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=False)
    finally:
        writer.close()
    del model, writer
    gc.collect()
    return verify(path, text, vision, mode)


def verify(path, text, vision, mode=None):
    gguf, _, _ = converter()
    reader = gguf.GGUFReader(str(path))
    info = {t.name: (t.tensor_type.name, t.n_elements) for t in reader.tensors}
    if not info:
        raise ValueError("Empty GGUF")
    if vision:
        if not any(k.startswith("v.") for k in info):
            raise ValueError("Missing vision tower in mmproj")
    else:
        layers = text["num_hidden_layers"]
        expected = {f"blk.{i}.ffn_{proj}_exps.weight" for i in range(layers)
                    for proj in ("gate", "up", "down")}
        tag = reader.fields.get(nvfp4_modes.GGUF_MODE_KEY)
        if (tag.contents() if tag else None) != mode:
            raise ValueError("Invalid Qwen4 NVFP4 activation mode")
        if mode and mode != "W4A4":
            names = reader.fields[gguf.Keys.General.TENSOR_EXTRA_NAME].contents()
            flags = reader.fields[gguf.Keys.General.TENSOR_EXTRA_PREC_A4].contents()
            if names != sorted(expected) or flags != [False] * len(expected):
                raise ValueError("Expected A4 disabled on every NVFP4 expert")
        packed = {k for k, (dtype, _) in info.items() if dtype == "NVFP4"}
        ple = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.PER_LAYER_TOKEN_EMBD]
        if (packed != expected or info[ple+".weight"][0] != "F8_E4M3"
                or info[ple+".scale"] != ("F32", 1)
                or f"blk.{layers}.nextn.eh_proj.weight" not in info
                or any(info[f"blk.{layers}.ffn_{p}_exps.weight"][0] != "BF16"
                       for p in ("gate", "up", "down"))):
            raise ValueError("Incomplete Qwen4 NVFP4 GGUF (experts, MTP or PLE)")
        base = text.get("rope_parameters", {}).get("rope_theta")
        if base is not None and reader.fields["qwen4exp.rope.freq_base"].contents() != base:
            raise ValueError("Invalid GGUF RoPE frequency")
        for k in packed:
            for suffix in (".scale", ".input_scale"):
                if info[k.removesuffix(".weight")+suffix] != ("F32", text["num_experts"]):
                    raise ValueError(f"Missing expert scale for {k}")
    del reader
    return len(info)
