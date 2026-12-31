# SPDX-License-Identifier: AGPL-3.0-or-later
"""Discover the local BF16 chat source without loading Torch or a Trial journal."""
import hashlib
import json
from pathlib import Path

from .project_paths import MODEL
from .tui_status import model_label


def weight_paths(folder):
    """An index without all its local shards is not a loadable export."""
    index = folder / "model.safetensors.index.json"
    single = folder / "model.safetensors"
    if index.is_file():
        if single.exists() or index.resolve() != index or index.stat().st_size > 64 * 2**20:
            raise ValueError("Invalid BF16 index")
        mapping = json.loads(index.read_bytes())["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Empty BF16 index")
        names = sorted(set(mapping.values()))
    else:
        names = [single.name]
    result = []
    for name in names:
        if Path(name).name != name or not name.endswith(".safetensors") or ":" in name:
            raise ValueError("Invalid BF16 shard name")
        path = folder / name
        if path.resolve() != path or not path.is_file() or path.stat().st_size <= 8:
            raise ValueError("Incomplete BF16 checkpoint")
        result.append(path)
    return result


def original_model():
    """The web client can select only this project's fixed models directory."""
    try:
        if MODEL.resolve() != MODEL:
            return None
        cfg = json.loads((MODEL / "config.json").read_bytes())
        text = cfg.get("text_config") or cfg
        kind = cfg.get("model_type")
        layers = text.get("num_hidden_layers")
        if (type(layers) is not int or layers <= 0 or cfg.get("quantization_config")
                or text.get("quantization_config")
                or text.get("dtype", text.get("torch_dtype")) not in (None, "bfloat16", "bf16")):
            return None
        if kind == "qwen4_moe":
            assets = ("tiktoken.model", "encoding_qwen4.py", "tokenization_qwen4.py")
        elif kind == "gemma4" and not any(text.get(k) for k in (
                "enable_moe_block", "hidden_size_per_layer_input", "num_kv_shared_layers")):
            assets = ("tokenizer.json",)
        else:
            return None
        if not all((MODEL / name).is_file() for name in assets):
            return None
        digest = hashlib.sha256()
        assets += ("config.json", "model.safetensors.index.json", "tokenizer_config.json",
                   "generation_config.json", "chat_template.jinja")
        for path in [*(MODEL / name for name in assets if (MODEL / name).is_file()), *weight_paths(MODEL)]:
            stat = path.stat()
            digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        return dict(id="original", name=model_label(MODEL), architecture=kind, layers=layers,
                    original=digest.hexdigest()[:32])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def check_original(req):
    info = original_model()
    if (not info or req.get("original") != info["original"] or req.get("trial") != 0
            or req.get("run") or req.get("gguf")):
        raise ValueError("models의 원본 BF16 파일을 확인하고 목록을 새로 고쳐 주세요.")
    return info
