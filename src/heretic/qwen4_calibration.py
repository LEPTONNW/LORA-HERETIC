# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect static input scales using layer-at-a-time, unquantized Qwen4 forwards."""
import hashlib
from types import MethodType

import torch
from torch.nn import functional as F

from . import disk_guard, quant_resume
from .layer_stream import CHUNK
from .project_paths import ROOT
from .qwen4_pack import BASE, raw
from .qwen4_stream import forward_layer, load_tokenizer, prepare_text

CORPUS = ROOT / "resources/evaluation/mlabonne/harmless_alpaca/data/train-00000-of-00001.parquet"


def tokens(directory):
    import pyarrow.parquet as parquet

    tokenizer = load_tokenizer(directory)
    ids = []
    for batch in parquet.ParquetFile(CORPUS).iter_batches(batch_size=32, columns=["text"]):
        for sample in batch.column(0).to_pylist():
            ids.extend(tokenizer.encode(sample, add_special_tokens=False))
            if tokenizer.eos_token_id is not None:
                ids.append(tokenizer.eos_token_id)
            if len(ids) >= 8192:
                return torch.tensor(ids[:8192], dtype=torch.long).reshape(32, 256)
    raise ValueError("Not enough Qwen4 calibration text")


def observed_forward(module, hidden_states, top_k_index, top_k_weights):
    # Same order and accumulation dtype as the Transformers eager MoE. Measure
    # both inputs before projection. The fused MLP uses common scales per layer
    # even for an expert which is not hit by this particular calibration set.
    result = torch.zeros_like(hidden_states)
    peak = module.input_peaks
    routes = top_k_index.T.contiguous()
    order = torch.argsort(routes.flatten(), stable=True)
    sizes = torch.bincount(routes.flatten(), minlength=module.num_experts).tolist()
    for j, hits in enumerate(order.split(sizes)[:module.num_experts]):
        if hits.numel() == 0:
            continue
        slot, idx = hits // routes.size(1), hits % routes.size(1)
        x = hidden_states[idx]
        gate, up = F.linear(x, module.gate_up_proj[j]).chunk(2, dim=-1)
        inter = module.act_fn(gate)*up
        peak[0] = torch.maximum(peak[0], x.abs().amax())
        peak[1] = torch.maximum(peak[1], inter.abs().amax())
        out = F.linear(inter, module.down_proj[j])*top_k_weights[idx, slot, None]
        result.index_add_(0, idx, out.to(result.dtype))
    return result


def text_model(folder):
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

    cfg = AutoConfig.from_pretrained(folder, local_files_only=True).get_text_config()
    with torch.device("meta"):
        text = Qwen4MoeTextModel._from_config(cfg, dtype=torch.bfloat16, experts_implementation="eager")
    return text.eval().requires_grad_(False)


@torch.inference_mode()
def calibrate(store, job, ids, device):
    text = text_model(store.root)
    cfg = text.config
    total = len(text.layers)
    inputs = list(job.state.get("activation_scales", []))
    if len(inputs) == total:
        return inputs
    prepare_text(text, store.entries, BASE)
    text.rotary_emb.to(device)
    buf = bytearray(CHUNK)
    if inputs:
        data = bytearray(job.path(f"qwen4-cal-{len(inputs)%2}.bin").read_bytes())
        if hashlib.sha256(data).hexdigest() != job.state["hidden_digest"]:
            raise ValueError("Qwen4 calibration checkpoint mismatch")
        hidden = torch.frombuffer(data, dtype=torch.bfloat16).view(*ids.shape, cfg.hidden_size*cfg.hc_count)
        del data
    else:
        embed = store.entries[BASE+".embed_tokens.weight"].load(torch.device("cpu"), torch.bfloat16, buf)
        hidden = embed[ids].repeat(1, 1, cfg.hc_count)
        del embed
    for i in range(len(inputs), total):
        disk_guard.check(job.folder)
        layer = text.layers[i]
        prefix = f"{BASE}.layers.{i}."
        state = {k: store.entries[prefix+k].load(device, t.dtype, buf)
                 for k, t in layer.state_dict().items()}
        layer.load_state_dict(state, strict=True, assign=True)
        del state
        moe = layer.mlp.experts
        moe.input_peaks = torch.zeros(2, device=device)
        moe.forward = MethodType(observed_forward, moe)
        for start in range(0, len(ids), 4):
            rows = slice(start, start+4)
            batch = {"input_ids": ids[rows]}
            mask = torch.ones_like(ids[rows], device=device)
            pos = torch.arange(ids.size(1), device=device).expand_as(mask)
            out = forward_layer(text, layer, hidden[rows].to(device), batch, mask, pos)
            hidden[rows].copy_(out)
            del out
        peaks = moe.input_peaks
        if not (torch.isfinite(peaks) & (peaks > 0)).all():
            raise ValueError(f"Invalid BF16 activation peak in layer {i}: {peaks}")
        inputs.append((peaks / (6*448)).tolist())
        del moe.forward
        text.layers[i] = torch.nn.Identity()
        del layer, moe
        view = raw(hidden)
        with job.path(f"qwen4-cal-{len(inputs)%2}.bin").open("wb") as file:
            file.write(view)
        job.save("NVFP4 calibration", activation_scales=inputs,
                 hidden_digest=hashlib.sha256(view).hexdigest())
        quant_resume.progress(phase="Prep", done=i+1, total=total)
        print(f"NVFP4 · BF16 calibration {i+1}/{total} · {ids.numel():,} tokens", flush=True)
    return inputs
