# SPDX-License-Identifier: AGPL-3.0-or-later
"""Use the converter's actual tensor inventory, never a model-name whitelist."""
from __future__ import annotations

import copy
import hashlib
import math
import re

import numpy as np

from .qwen4_gguf import converter

RECIPE = "portable-gsq-v1"


def prepare(folder, store, config, path, name):
    gguf = converter()[0]
    from conversion import TEXT_MODEL_MAP, ModelType, get_model_architecture, get_model_class

    cfg = copy.deepcopy(config)
    # Resolve only missing declarations, using the exact registered HF model
    # type. Never replace an explicit custom architecture with a lookalike.
    text = cfg.get("text_config") or {}
    if (not cfg.get("architectures") and not text.get("architectures")
            and cfg.get("model_type") and cfg["model_type"] not in TEXT_MODEL_MAP
            and "ssm_cfg" not in cfg):
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
        declared = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(cfg["model_type"])
        if isinstance(declared,str) and declared in TEXT_MODEL_MAP:
            cfg["architectures"] = [declared]
    if isinstance(text,dict) and text.get("architectures")==[]:
        text.pop("architectures")
    if cfg.get("text_config","") is None:
        cfg.pop("text_config")
    try:
        arch = get_model_architecture(cfg, ModelType.TEXT)
    except (KeyError, ValueError, NotImplementedError):
        arch = None
    cls = None
    if arch in TEXT_MODEL_MAP:
        try:
            cls = get_model_class(arch)
        except KeyError as error:
            # A small number of b12977 entries register the projector only.
            if error.args != (arch,):
                raise
    if cls is None:
        from .quant_portable_format import build
        print(f"Heretic GGUF · {arch or cfg.get('model_type')} · original names + restore loader", flush=True)
        return build(folder, store, config, path, name)
    if TEXT_MODEL_MAP[arch] == "qwen4exp" and not any(
            re.search(r"(?:^|\.)mtp\.", k) for k in store.entries):
        # The converter defaults to expecting an MTP branch. Do not change
        # the shared class or subsequent exports which actually contain MTP.
        cls = type("Qwen4TextOnly", (cls,), dict(model_arch=cls.model_arch, no_mtp=True))
    model = cls(folder, gguf.LlamaFileType.MOSTLY_BF16, path, hparams=cfg, model_name=name)
    rope = getattr(model, "rope_parameters", None)
    if isinstance(rope,dict) and rope.get("rope_type") == "default" and "factor" not in rope:
        model.rope_parameters = {k:v for k,v in rope.items() if k != "rope_type"}
    deepseek = arch in ("DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM", "DeepseekV32ForCausalLM")
    if deepseek:
        # The joint KV-B projection has one slice per query head in HF MLA.
        # Some releases separately declare fewer KV heads for the attention cache.
        hp = model.hparams
        width = hp["qk_nope_head_dim"] + hp["v_head_dim"]
        rows = {v.shape[0] for k,v in store.entries.items() if k.endswith(".kv_b_proj.weight")}
        if rows == {width*hp["num_attention_heads"]}:
            hp["num_key_value_heads"] = hp["num_attention_heads"]
    # Retain symbolic *operations* for inverse row mapping. No source weights
    # are realized here. Projections may be split, fused or permuted by the converter.
    filtered = {v:k for k,v in model._source_tensor_names.items() if v is not None}
    model.hf_operands = {}
    model.gguf_operands = {}
    modify = model.modify_tensors
    def project(value, source, bid):
        # Recent Transformers saves each expert projection as a single 3D
        # parameter. The upstream DeepSeek converter expects 3N tensors.
        if deepseek and len(value.shape)==3 and ".mlp.experts." in source:
            stem, _, proj = source.removesuffix(".weight").rpartition(".")
            if proj in ("gate_up_proj","down_proj"):
                h, d = model.hparams["hidden_size"], model.hparams["moe_intermediate_size"]
                n = model.hparams["n_routed_experts"]
                expected = (n,2*d,h) if proj=="gate_up_proj" else (n,h,d)
                if tuple(value.shape)!=expected:
                    raise ValueError(f"Wrong packed expert layout for {source}")
                if proj=="gate_up_proj":
                    yield model.map_tensor_name(stem+".gate_proj.weight"), value[:, :d, :]
                    yield model.map_tensor_name(stem+".up_proj.weight"), value[:, d:, :]
                else:
                    yield model.map_tensor_name(stem+".down_proj.weight"), value
                return
        yield from modify(value, source, bid)

    def track(value, source, bid):
        if source in filtered and len(value.shape)>=2:
            model.hf_operands[id(value)] = (filtered[source],value)
        for dest, projected in project(value, source, bid):
            if len(projected.shape)>=2:
                model.gguf_operands[dest] = projected
            yield dest, projected
    model.modify_tensors = track
    model.prepare_tensors()
    model.modify_tensors = modify
    if len(model.gguf_writer.tensors) != 1 or not model.gguf_writer.tensors[0]:
        raise ValueError("Expected a single, non-empty GGUF tensor inventory")
    return model


def origins(model, store):
    """Match input moments to the corresponding projection, including fused MoE stacks."""
    if hasattr(model, "original_names"):
        return {k:[v] for k,v in model.original_names.items()}
    keys = model.gguf_writer.tensors[0]
    sources = {}
    for original, filtered in getattr(model, "_source_tensor_names", {}).items():
        if original not in store.entries or not filtered:
            continue
        src = re.sub(r"\.experts\.\d+\.", ".experts.", filtered)
        src = src if src.endswith(".weight") else src + ".weight"
        for candidate in ([src.replace("gate_up_proj", part) for part in ("gate_proj","up_proj")]
                          if "gate_up_proj" in src else [src]):
            try:
                key = model.map_tensor_name(candidate)
            except (ValueError, KeyError, NotImplementedError):
                continue
            if key in keys:
                sources.setdefault(key, []).append(original)
    def leaves(v):
        if id(v) in model.hf_operands:
            yield model.hf_operands[id(v)][0]
        elif isinstance(v,(tuple,list)):
            for element in v:
                yield from leaves(element)
        elif hasattr(type(v), "_recurse_apply"):
            yield from leaves(v._args)
    for dest, v in model.gguf_operands.items():
        names = list(dict.fromkeys(leaves(v)))
        if names:
            sources[dest] = names
    return sources


def group(key):
    if any(s in key for s in ("token_embd", "embed_tokens", "lm_head", "word_embeddings")) or key == "output.weight":
        return "embedding"
    if any(s in key for s in ("attn", "attention", "q_proj", "k_proj", "v_proj")):
        return "attention"
    if any(s in key for s in ("mlp", "ffn", "expert", "feed_forward")):
        return "mlp"
    return "other"


def quantizable(key, info):
    return (info.dtype.name in ("F16","BF16","F32") and len(info.shape) >= 2
            and info.shape[-1] % 32 == 0 and 0 < info.shape[-1] <= 65536
            and math.prod(info.shape) > 0
            and not any(s in key for s in ("ffn_gate_inp", "router", "norm.", "position_emb",
                "pos_embd", "conv", "rotary", "ssm_a", "ssm_d.", "ssm_beta", ".hc_",
                "output_hc", "nextn_", "nextn.", "rope_freqs"))
            and not key.endswith((".bias", ".scale", "_scale", ".scales")))


def choices(key, info, profile):
    from .quant_budget import WIDE_ORDER
    if not quantizable(key, info):
        return [info.dtype.name]
    cols = info.shape[-1]
    if "per_layer_token_embd" in key or "ngram" in key:
        return ["Q8_0"]
    if profile == "NVFP4":
        return ["NVFP4" if cols % 64 == 0 and group(key) != "embedding" else "Q8_0"]
    if cols % 256 or profile == "Q8_0":
        return ["Q8_0"]
    if profile == "Q6_K":
        return ["Q6_K"]
    if profile == "Q5_K_M":
        return ["Q6_K" if any(s in key for s in ("attn_v.", "ffn_down", "down_proj", "v_proj"))
                or group(key) == "embedding" else "Q5_K"]
    if group(key) == "embedding":
        if profile == "GSQ":
            return ["Q3_K","Q4_K","Q5_K","Q6_K","Q8_0"]
        return ["Q4_K","Q5_K","Q6_K"] if profile == "Q4_K_M" else ["Q3_K","Q4_K","Q8_0"]
    if profile == "Q4_K_M":
        return ["Q3_K","Q4_K","Q5_K","Q6_K"]
    if profile == "GSQ":
        return [*WIDE_ORDER, "Q3_K", "Q5_K", "Q6_K"]
    return list(WIDE_ORDER)


def size(gguf, info, kind):
    if kind == info.dtype.name:
        return info.nbytes
    n, b = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[kind]]
    if info.shape[-1] % n:
        raise ValueError(f"{kind} cannot represent {info.shape}")
    return math.prod(info.shape)//n*b


def eager(t):
    # gguf.to_eager memoizes the whole conversion graph, including all prior
    # expert stacks. Do not keep any realized operands alive after a matrix.
    if isinstance(t, (tuple,list)):
        return type(t)(eager(x) for x in t)
    if not hasattr(type(t), "_recurse_apply"):
        return t
    if t._data is not None:
        return t._data
    value = t._func(*eager(t._args), **t._kwargs)
    if value.shape != t._meta.shape or value.dtype != t._meta.dtype:
        raise ValueError("Bad lazy tensor metadata")
    return value


def matrices(info):
    """Yield a view of one converter shard at a time, including Qwen PLE."""
    import torch
    tensor = info.tensor
    chunks = getattr(tensor, "_chunks", None) if type(tensor).__name__ == "LazyChunkedTensor" else None
    total = 0
    for load in chunks or [lambda: eager(tensor)]:
        part = load()
        raw = np.asarray(part)
        if raw.dtype == np.uint8 and info.dtype.name == "BF16":
            value = torch.from_numpy(raw.view(np.uint16)).view(torch.bfloat16)
        elif raw.dtype == np.uint8 and info.dtype.name == "F16":
            value = torch.from_numpy(raw.view(np.float16))
        else:
            value = torch.from_numpy(raw)
        value = value.reshape(-1,info.shape[-1])
        total += value.numel()
        yield value
        del part, raw, value
    if total != math.prod(info.shape):
        raise ValueError(f"Converted shape mismatch {info.shape}")


def sampled(info, count):
    import torch
    total = math.prod(info.shape[:-1])
    ids = torch.linspace(0, total-1, min(total, count)).round().long()
    samples = []
    offset = 0
    for matrix in matrices(info):
        take = ids[(ids>=offset) & (ids<offset+len(matrix))]-offset
        if len(take):
            samples.append(matrix.index_select(0,take))
        offset += len(matrix)
    return torch.cat(samples).float()


def verify(path, expected, digest=None):
    g = converter()[0]
    reader = g.GGUFReader(str(path))
    tensors = {t.name:t for t in reader.tensors}
    if len(tensors) != len(reader.tensors) or set(tensors) != set(expected):
        raise ValueError("GGUF tensor inventory differs from the export plan")
    for key, rec in expected.items():
        t = tensors[key]
        if (list(map(int,t.shape[::-1])) != rec["shape"] or t.tensor_type.name != rec["type"]
                or t.n_bytes != rec["bytes"]):
            raise ValueError(f"GGUF shape/type/byte mismatch: {key}")
        if digest and key in digest and hashlib.sha256(t.data).hexdigest() != digest[key]:
            raise ValueError(f"GGUF payload mismatch: {key}")
    return True
