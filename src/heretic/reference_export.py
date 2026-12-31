# SPDX-License-Identifier: AGPL-3.0-or-later
"""Explicit, pinned BF16 imports. A reference never becomes an Optuna observation."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

from .disk_guard import check
from .project_paths import QUANT_TOOLS
from . import oathburn_recipe


# Only this adapter can be fetched. The Oathburn recipe is entirely local.
SOURCE = dict(
    repository="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
    revision="0977e82240672727eaeb3e35ea4986292b7cee53",
    file="Qwen4-35B-A3B-Uncensored-LoRA.gguf",
    sha256="d9f44af775ba702c6f4ca89febedff25b2823865fab25c85a33622df9ffc9042",
    bytes=107_287_392,
)
SCALE = 1.8
ATTN = list(range(3, 40, 4))
SETTINGS = dict(
    base="original BF16", scale=SCALE, applications=1, rank=1, alpha=1.0,
    direction_set="enru_t", direction_row=28, per_layer=False, layer_weights="all 1",
    layers_zero_based=[0, 39], sites=122, attn_output_layers=ATTN,
    ssm_out_layers=[i for i in range(40) if i not in ATTN],
    ffn_down_shexp="all", ffn_down_exps="all", routed_experts_per_layer=256,
    additional_tensors=["blk.1.ple_value.weight", "token_embd.weight"],
    v6_update=False, repair_lora=False,
)


def supported(item):
    if oathburn_recipe.matches(item):
        return True
    return (isinstance(item, dict) and item.get("kind") == "manual-reference"
            and item.get("title") == "AtomicChat v1.8"
            and item.get("model") == "Qwen/Qwen4-35B-A3B" and item.get("precision") == "BF16"
            and item.get("evaluated") is False and item.get("scores") is None
            and item.get("source") == SOURCE and item.get("reference_settings") == SETTINGS)


def selection(journal, number, run, signature, token):
    path = journal.parent / "references" / f"Trial-{number}.json"
    if path.resolve() != path or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("참고 Trial 설정 파일을 확인하세요.")
    data = path.read_bytes()
    item = json.loads(data)
    if (hashlib.sha256(data).hexdigest() != token or not supported(item)
            or item.get("trial") != number or item.get("run_id") != run
            or item.get("layer_model") != signature):
        raise ValueError("참고 Trial이 변경되었습니다. 다시 선택하세요.")
    if oathburn_recipe.matches(item):
        return dict(kind="local_ara_refit", title=item["title"], source=oathburn_recipe.SOURCE,
                    reference_settings=oathburn_recipe.RECIPE, reference_sha256=token)
    return dict(kind="external_lora", title=item["title"], source=SOURCE,
                reference_settings=SETTINGS, reference_sha256=token)


def _validate_file(path):
    if path.resolve() != path or not path.is_file() or path.stat().st_size != SOURCE["bytes"]:
        raise ValueError(f"Invalid v1.8 adapter file or size: {path}")
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SOURCE["sha256"]:
            raise ValueError(f"Invalid v1.8 adapter SHA-256: {path}")


def adapter_file(folder, notify):
    """Cache the official adapter only after a complete, verified download."""
    dst = folder / SOURCE["file"]
    if not dst.exists():
        url = "{repository}/resolve/{revision}/{file}".format(**SOURCE)
        expected = SOURCE["bytes"]
        notify("download", percent=0)
        with tempfile.TemporaryDirectory(dir=folder, prefix=".lora-") as tmp:
            staging = Path(tmp) / "adapter.part"
            with urllib.request.urlopen(url, timeout=60) as response, staging.open("xb") as out:
                if response.status != 200 or not response.geturl().startswith("https://"):
                    raise OSError("Incomplete or insecure adapter response")
                size = 0
                while chunk := response.read(2 << 20):
                    check(folder)
                    size += len(chunk)
                    if size > expected:
                        raise ValueError("Unexpected v1.8 LoRA size")
                    out.write(chunk)
                    notify("download", percent=100 * size // expected)
            _validate_file(staging)
            try:
                staging.rename(dst)
            except FileExistsError:
                pass  # Another Windows export finished first. Verify its file too.
    _validate_file(dst)
    return dst


def targets():
    base = "model.language_model"
    yield "token_embd.weight", f"{base}.embed_tokens.weight"
    yield "blk.1.ple_value.weight", f"{base}.layers.1.ple.value_proj.weight"
    for i in range(40):
        block = f"{base}.layers.{i}"
        if i in ATTN:
            yield f"blk.{i}.attn_output.weight", f"{block}.self_attn.o_proj.weight"
        else:
            yield f"blk.{i}.ssm_out.weight", f"{block}.linear_attn.out_proj.weight"
        yield f"blk.{i}.ffn_down_shexp.weight", f"{block}.mlp.shared_expert.down_proj.weight"
        yield f"blk.{i}.ffn_down_exps.weight", f"{block}.mlp.experts.down_proj"


def to_hf(name, a, b, shape):
    """Undo GGUF's embedding transpose and grouped linear-attention V-head order."""
    if name == "token_embd.weight":
        a, b = b.T, a
    elif name.endswith(".ssm_out.weight"):
        a = a.reshape(2, 16, 128).transpose(0, 1).reshape(1, 4096)
    batch, rows, cols = shape[:-2], shape[-2], shape[-1]
    if a.shape != (*batch, 1, cols) or b.shape != (*batch, rows, 1):
        raise ValueError(f"Incompatible v1.8 LoRA dimensions: {name}")
    return a.contiguous(), b.contiguous()


def factors(store, folder, notify):
    import torch
    from .layer_stream import AdapterFactors
    from .qwen4_nvfp4 import supported as qwen4_supported

    cfg = json.loads((store.root / "config.json").read_bytes())
    text = cfg.get("text_config", {})
    if not qwen4_supported(cfg) or (text.get("linear_num_key_heads"),
            text.get("linear_num_value_heads"), text.get("linear_value_head_dim")) != (16, 32, 128):
        raise ValueError("AtomicChat v1.8에는 Qwen4 35B A3B BF16 원본이 필요합니다.")
    mapping = dict(targets())
    for key in mapping.values():
        if key not in store.entries or store.entries[key].dtype != "BF16":
            raise ValueError(f"Missing BF16 target: {key}")
    library = QUANT_TOOLS / "llama.cpp-b12977" / "gguf-py"
    if str(library) not in sys.path:
        sys.path.insert(0, str(library))
    import gguf

    path = adapter_file(folder, notify)
    notify("bank")
    reader = gguf.GGUFReader(str(path))
    data = {t.name: t.data for t in reader.tensors}
    expected = {key + ".lora_" + side for key in mapping for side in ("a", "b")}
    if (len(mapping) != SETTINGS["sites"] or set(data) != expected
            or reader.fields["general.architecture"].contents() != "qwen4exp"
            or reader.fields["adapter.lora_alpha"].contents() != 1.0):
        raise ValueError("Unexpected Qwen4 v1.8 LoRA layout")
    result = {}
    for name, key in mapping.items():
        a, b = (torch.from_numpy(data[name + ".lora_" + side].copy()) for side in ("a", "b"))
        a, b = to_hf(name, a, b, store.entries[key].shape)
        if (a.dtype != torch.float32 or b.dtype != torch.float32
                or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
            raise ValueError(f"Invalid v1.8 factors: {name}")
        result[key] = AdapterFactors(a, b, SCALE)
    return result
