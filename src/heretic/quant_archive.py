# SPDX-License-Identifier: AGPL-3.0-or-later
"""Publish independent per-phase GGUFs without changing the overall incumbent."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from .quant_guard import OUTPUT_FIRST, output_check

STAGES = ("Fast", "RCO", "BlockJoint")


def _snapshot(result):
    # A normal, selectable GGUF with per-layer measurements and exact plan.
    # Omit the optimizer trace and any previous file's retirement permission.
    return {k:copy.deepcopy(result[k]) for k in (
        "plan", "target_bpw", "actual_bpw", "types", "quality", "parameters",
        "iq_formats", "projection_floors", "embedding_imatrix", "rco_groups",
        "tensor_bytes", "format", "precision_floor", "gguf_profile", "matrix_bpw",
        "payload_bpw", "file_bpw", "matrix_elements_by_type", "weight_share_pct",
        "layer_bytes", "lookup") if k in result}


def track(job, stage, tag, handle, result, rank, *, digest=None):
    """Pin a phase leader in the same transaction as the candidate record."""
    state = job.state
    best = state.get("stage_best")
    if stage not in STAGES or stage in state.get("archives", {}):
        raise ValueError("Unexpected GGUF archive stage")
    if best:
        if best["stage"] != stage:
            raise ValueError("Previous GGUF phase is still pending")
        if not output_check(rank, best["rank"])["passed"]:
            return False
    slot = job.other()
    if Path(handle.name) != job.path(slot+".part"):
        raise ValueError("Unexpected GGUF phase slot")
    state["stage_best"] = dict(stage=stage, slot=slot, tag=tag, rank=list(rank),
                               digest=digest or job.seal(handle), result=_snapshot(result))
    return True


def publish(job, stage):
    """Commit bytes first, then catalog, then checkpoint. Recover across either rename."""
    from . import quantization as q
    from .quant_selection import _publish_bytes

    state = job.state
    archives = state.get("archives", {})
    if stage in archives:
        return
    ctx = job.export_context
    best = state.get("stage_best")
    if stage not in STAGES or (best and best["stage"] != stage):
        raise ValueError("GGUF phase does not match checkpoint")
    # Fast is the overall winner at its boundary. If the joint pass accepted
    # no layers, preserve its unchanged parent with the original measurements.
    entry = best or state
    tag, digest, slot = entry["tag"], entry["digest"], entry["slot"]
    if slot not in ("a", "b", "c"):
        raise ValueError("Invalid GGUF archive source")
    result = _snapshot(best["result"] if best else state["winner"])
    source = job.path(slot+".part")
    size = source.stat().st_size
    marker = dict(stage=stage, job=job.key, selected=tag, unchanged=stage=="BlockJoint" and not best,
                  overall_winner=state["tag"])
    result.update(ctx, size=size, sha256=digest, stage_archive=marker,
                  plan_selection=dict(selected=tag, acceptance_policy=OUTPUT_FIRST,
                                      scope="stage", candidates=[r for r in state["records"] if r["tag"]==tag]))
    if "token_embd.weight" in result["plan"]:
        result["embedding_type"] = result["plan"]["token_embd.weight"]
    profile = ctx["profile"]
    pending = state.get("archive_pending")
    if pending:
        if pending["stage"] != stage or pending["digest"] != digest or pending["tag"] != tag:
            raise ValueError("Changed GGUF archive checkpoint")
        target = q.destination(pending["name"], profile)
    else:
        suffix = f"-{stage}-Best-{job.key[:8]}-{q.QUALITY_SUFFIX[ctx['quality_mode']]}"
        stem = q.base_name(state["identity"]["name"])[:128-len(suffix)]
        target = q.refine_target(stem+suffix, profile)
        job.save(archive_pending=dict(stage=stage, name=target.stem, tag=tag, digest=digest))
    target.parent.mkdir(parents=True, exist_ok=True)
    if q.retain_tokenizer(q.ROOT / ctx["source"]) != ctx["tokenizer"]:
        raise ValueError("단계별 저장 도중 토크나이저가 변경되었습니다.")
    side = target.with_suffix(".gguf.json")
    if os.path.lexists(target):
        if not pending or not q.plain(target) or not target.is_file() or target.stat().st_size != size:
            raise ValueError("GGUF archive destination conflict")
        with target.open("rb") as saved:
            if hashlib.file_digest(saved, "sha256").hexdigest() != digest:
                raise ValueError("GGUF archive checksum mismatch")
        if os.path.lexists(side) and (not side.is_file() or not q.plain(side)):
            raise ValueError("Invalid GGUF archive manifest")
    else:
        if os.path.lexists(side):
            raise ValueError("GGUF archive manifest already exists")
        tmp = job.path("archive.part")
        with source.open("rb") as file:
            _publish_bytes(file, tmp, profile, result, intermediate=True)
        if result["sha256"] != digest:
            raise ValueError("GGUF phase leader checksum mismatch")
        tmp.rename(target)
    # Round-trip integer map keys exactly as the resume JSON reader will.
    result = json.loads(json.dumps(result, allow_nan=False))
    q._publish_manifest(target, job.path("archive.partial.json"), result, recovering=True)
    record = dict(marker, path=target.relative_to(q.ROOT).as_posix(), size=size, sha256=digest,
                  selection=result["quality"]["selection"]["metrics"], report=result["quality"]["metrics"])
    job.save(archives={**archives, stage:record}, archive_pending=None, stage_best=None)
    if stage == "RCO":
        # A third slot is needed only while two distinct leaders are live.
        # Both are now durable. Reuse two slots for joint and scale passes.
        spare = next(s for s in ("c","b","a") if s not in (state["slot"], job.other()))
        path = job.path(spare+".part")
        if path.is_file():
            with path.open("r+b") as unused:
                unused.truncate(0)
