# SPDX-License-Identifier: AGPL-3.0-or-later
"""Guarded GGML row edits and per-layer full-output checks during stage 07."""
from __future__ import annotations

import hashlib
import math
from dataclasses import replace

import numpy as np
import torch

POLICY = "guarded-output-layers-v2"
CODE_LIMIT = 2
SCALE_STEPS = 2


def rules():
    from .quant_high import OUTPUT_EVERY
    from .quant_high_output import LONG_CONTEXT, LONG_POINTS
    return dict(version=POLICY, code_limit_pct=CODE_LIMIT, tail_limit_pct=CODE_LIMIT,
                scale_steps=SCALE_STEPS, output_every=OUTPUT_EVERY, extra_kl_from="midpoint",
                strict_kl=True, long_context=LONG_CONTEXT, long_positions_per_sequence=LONG_POINTS)


def trim_rows(old, new, costs, benefits, budget):
    """Spend a projection's code budget only on whole, already validated rows."""
    if int(costs.sum()) <= budget:
        return 0
    changed = np.flatnonzero(costs)
    # Stable row order resolves equal gains. Zero-code scale edits are free.
    order = changed[np.argsort(-benefits[changed] / costs[changed], kind="stable")]
    skipped = []
    for row in order:
        if costs[row] <= budget:
            budget -= int(costs[row])
        else:
            skipped.append(row)
    # Bound the temporary allocation for wide MLP projections.
    for start in range(0, len(skipped), 128):
        indices = skipped[start:start+128]
        new[indices] = old[indices]
    costs[skipped] = 0
    return len(skipped)


def scale_bytes(p):
    """Extract exact FP16 bits, including both K scale/min fields."""
    from .quant_block import SCALES
    if p.kind.name == "IQ1_M":
        words = p.data[..., 48:56].view("<u2")
        shift = np.array([12, 8, 4, 0], dtype=np.uint16)
        bits = np.bitwise_or.reduce((words & 0xf000) >> shift, axis=-1)
        return bits[..., None].view(np.uint8)
    offsets = [offset % p.data.shape[-1] for offset in SCALES[p.kind.name]]
    return np.concatenate([p.data[..., i:i+2] for i in offsets], axis=-1)


def set_scales(p, scales):
    from .quant_block import SCALES
    offsets = SCALES[p.kind.name]
    if scales.dtype != np.uint8 or scales.shape != (*p.data.shape[:2], 2*max(1, len(offsets))):
        raise ValueError("Incompatible guarded GGML scales")
    if p.kind.name == "IQ1_M":
        words = p.data[..., 48:56].view("<u2")
        shift = np.array([12, 8, 4, 0], dtype=np.uint16)
        words[:] = (words & 0xfff) | ((scales.view("<u2") << shift) & 0xf000)
    for j, offset in enumerate(offsets):
        i = offset % p.data.shape[-1]
        p.data[..., i:i+2] = scales[..., 2*j:2*j+2]


def scale_candidate(packed, proposed):
    result = {}
    for name, original in packed.items():
        p = result[name] = replace(original, data=original.data.copy())
        set_scales(p, scale_bytes(proposed[name]))
    return result


def save_scales(job, index, matrices, *, raw=None, original=None):
    """Archive two-step scales and the independent row decision in one small patch."""
    from .disk_guard import save_tensors
    name = f"joint-scales-2step-{index:03d}.safetensors"
    tensors = {}
    for key,p in matrices.items():
        filtered = scale_bytes(p)
        bits = raw[key] if raw is not None else filtered
        keep = (np.any(filtered != scale_bytes(original[key]), axis=(1,2)) if original is not None
                else np.ones(p.shape[0], dtype=bool))
        if not np.array_equal(bits[keep], filtered[keep]):
            raise ValueError("Scale row guard changed an accepted scale")
        tensors[key] = torch.from_numpy(bits).contiguous()
        tensors[key+".keep"] = torch.from_numpy(keep)
    sha = save_tensors(job, job.path(name), tensors)
    return dict(file=name, sha256=sha, types={k:p.kind.name for k,p in matrices.items()},
                shapes={k:list(p.shape) for k,p in matrices.items()})


def index_scales(job, reader, records):
    """Keep the recipe and base digest readable after the job retires state.json."""
    import dense31 as d
    from .quant_block import NAMES
    from .quant_resume import _json
    from .disk_guard import payload
    layers = []
    for row in records:
        patch = row.get("scale_patch")
        if not patch:
            continue
        keys = d.paths(row["layer"])
        layers.append(dict(patch, layer=row["layer"],
                           tensors={k:reader.names[keys[NAMES[k]]] for k in patch["types"]},
                           path=str(payload(job, job.path(patch["file"]))),
                           local_nmse=row["block_comparison"]["scale_only"]))
    if not layers:
        return None
    path = job.path("joint-scales-2step.json")
    _json(path, dict(guard=rules(), parent_sha256=job.state.get("digest"),
                     parent_tag=job.state.get("tag"), layers=layers))
    return str(path)


def load_scales(job, index, record, packed):
    from safetensors.torch import load_file
    from .disk_guard import payload
    if (record["file"] != f"joint-scales-2step-{index:03d}.safetensors"
            or record["types"] != {k:p.kind.name for k,p in packed.items()}):
        raise ValueError("Guarded scale layout changed")
    path = payload(job, job.path(record["file"]))
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != record["sha256"]:
            raise ValueError("Guarded scale checkpoint changed")
    data = load_file(str(path), device="cpu")
    if data.keys() != set(packed) | {k+".keep" for k in packed}:
        raise ValueError("Incomplete guarded scale checkpoint")
    for k,p in packed.items():
        keep = data[k+".keep"]
        if keep.dtype != torch.bool or tuple(keep.shape) != (p.shape[0],):
            raise ValueError("Invalid scale row mask")
        bits = data[k].numpy()
        guarded = scale_bytes(p)
        if bits.shape != guarded.shape or bits.dtype != guarded.dtype:
            raise ValueError("Invalid scale patch bytes")
        mask = keep.numpy()
        guarded[mask] = bits[mask]
        set_scales(p, guarded)


def _passes(previous, candidate, *, strict):
    """Compare the exact hit counts, never a rounded percentage."""
    for item in (previous, candidate):
        if (not isinstance(item, dict) or not math.isfinite(item["kl"]) or item["kl"] < 0 or
                not isinstance(item["hits"],int) or not isinstance(item["positions"],int) or
                item["sequences"] <= 0 or
                not 0 <= item["hits"] <= item["positions"] or item["positions"] <= 0 or
                not math.isclose(item["top1"], 100*item["hits"]/item["positions"])):
            raise ValueError("Invalid stage 07 output metrics")
    if previous["positions"] != candidate["positions"] or previous["sequences"] != candidate["sequences"]:
        raise ValueError("Stage 07 output validation set changed")
    reduced = candidate["kl"] < previous["kl"] if strict else candidate["kl"] <= previous["kl"]
    return reduced and candidate["hits"] >= previous["hits"]


def accepts(previous, candidate, *, changed=True):
    overall = _passes(previous, candidate, strict=changed)
    long = _passes(previous.get("long_context_8192_plus"),
                   candidate.get("long_context_8192_plus"), strict=False)
    return overall and long


def selection_passes(parent, candidate):
    """Use only the independent selection split for the final stage-07 promotion."""
    if candidate["token_ids_sha256"] != parent["token_ids_sha256"]:
        raise ValueError("Stage 07 full selection inputs changed")

    def values(split):
        def unpack(metrics):
            return dict(kl=metrics["kl_divergence"], top1=metrics["top1_agreement_pct"],
                        hits=metrics["top1_matches"], positions=metrics["positions"],
                        sequences=split["sequences"])
        return dict(unpack(split["metrics"]),
                    long_context_8192_plus=unpack(split["long_context_8192_plus"]))
    return accepts(values(parent), values(candidate))


def restore_layer(parent, reader, row, job, *, scale_only=False):
    """Restore just this layer from the sealed GGUF. No earlier layer is touched."""
    import dense31 as d
    from .quant_block import NAMES, Packed

    index = row["layer"]
    keys = d.paths(index)
    packed = {}
    for name in row["projections"]:
        tensor = reader.tensors[reader.names[keys[NAMES[name]]]]
        target = memoryview(tensor.data).cast("B")
        parent.seek(tensor.data_offset)
        if parent.readinto(target) != target.nbytes:
            raise EOFError("Incomplete sealed GSQ parent")
        if scale_only:
            packed[name] = Packed.from_tensor(tensor, row["scale_patch"]["shapes"][name],
                                              d.gguf.GGML_QUANT_SIZES)
    if scale_only:
        load_scales(job, index, row["scale_patch"], packed)


def record_replay(row, scaled):
    comparison = row["block_comparison"]
    zero = dict.fromkeys(row["projections"], 0)
    old = dict(selected=comparison["selected"], before_nmse=row["before_nmse"],
               after_nmse=row["after_nmse"], changed_codes=row["code_search"]["changed_codes"],
               best_step=row["best_step"])
    return dict(row, accepted=scaled, accepted_rows=comparison["scale_rows"] if scaled else zero,
                best_step=comparison["scale_step"] if scaled else 0,
                after_nmse=comparison["scale_only"] if scaled else row["before_nmse"],
                after_by_length=comparison.get("scale_by_length") if scaled else row.get("before_by_length"),
                block_comparison=dict(comparison, first_attempt=old,
                                      selected="scale_only" if scaled else "original"),
                code_search=dict(row["code_search"], changed_codes=0, changed_by_projection=zero))


def validate_layer(job, parent, reader, stream, records, previous, incoming, pending=None):
    """Gate the tentative row edit and its fixed-code fallback on the same incoming state."""
    index = previous["depth"]
    end = index + 1
    if end != len(records) or records[-1]["layer"] != index:
        raise ValueError("Non-consecutive stage 07 layer")
    row = records[-1]
    output = stream.public.output
    if pending is None:
        score = output.validate(stream, end)
        if accepts(previous, score, changed=row["accepted"]):
            return dict(score, decision="accepted" if row["accepted"] else "unchanged", start=index)
        if not row["accepted"]:
            raise ValueError("Unchanged stage 07 layer did not reproduce the prior output bounds")
        # A restart before the next stream commit must retry from the original
        # GGUF and incoming residual, never a partially written rejected layer.
        pending = dict(start=index, end=end, failed=score, last=row)
        job.save(joint_retry=pending)
    if pending["start"] != index or pending["end"] != end or pending["failed"]["depth"] != end:
        raise ValueError("Stale stage 07 retry")
    failed = pending["failed"]
    comparison = row["block_comparison"]
    attempts = [dict(failed, candidate=comparison["selected"])]
    print(f"GSQ · layer {end} · KL {previous['kl']:.6f} → {failed['kl']:.6f} · "
          f"Top-1 {previous['top1']:.2f}% → {failed['top1']:.2f}% · rejected", flush=True)

    def replay(scale_only):
        restore_layer(parent, reader, row, job, scale_only=scale_only)
        stream.student = None
        stream.student = output.advance(stream, incoming, index, end)
        return output.validate(stream, end)

    scaled = False
    if (row.get("scale_patch") and comparison["selected"] != "scale_only"
            and comparison["scale_only"] < row["before_nmse"]):
        score = replay(True)
        attempts.append(dict(score, candidate="scale_only"))
        scaled = accepts(previous, score)
    if not scaled:
        score = replay(False)
        if not accepts(previous, score, changed=False):
            raise ValueError("Restored GGUF did not reproduce the accepted KL/Top-1 bounds. "
                             "Paused before the next layer.")
    decision = "scale_only" if scaled else "rollback"
    records[-1] = record_replay(row, scaled)
    print(f"GSQ · layer {end} · {decision} · KL {score['kl']:.6f} · "
          f"Top-1 {score['top1']:.2f}%", flush=True)
    return dict(score, decision=decision, start=index, attempts=attempts)
