# SPDX-License-Identifier: AGPL-3.0-or-later
"""Second pass on the original rows. Keep Fast data and the two schedules independent."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .quant_guard import VERSION
from .quant_resume import _json, _path
from .quant_search import MODES, tiers

IQ = ("IQ2_S", "IQ3_S")


def schedules(rows, mode):
    # Freeze tiers BEFORE remeasurement. Allocation must never change the
    # encoder used to estimate a particular matrix/format pair.
    config = MODES[mode]
    result = {}
    for fmt in IQ:
        assignment = {r["name"]:fmt for r in rows}
        steps = tiers(rows, config["steps"], assignment if mode == "balanced" else None)
        result[fmt] = {}
        for key, count in steps.items():
            choices = config["choices"]
            if mode == "balanced":
                choices = choices[config["steps"].index(count)]
            result[fmt][key] = dict(steps=count, choices=choices, guard=True)
    return result


def tile_size(cols):
    return max(1, min(1024, (4*2**20)//cols))


def _matrix(iq, row, axes, policies):
    import torch
    from .quant_joint import encode

    key = row["name"]
    x, h, z = axes
    w = iq.sample_w(key, row["rows"])
    denom = (x @ w.to(x.dtype).T).float().square().mean(1).clamp_min(1e-20)
    power = denom[:iq.SAMPLES].mean().clamp_min(1e-14)
    measured = copy.deepcopy(row)
    for i, kind in enumerate(iq.types):
        # Only IQ2_S and IQ3_S have a different encoder. All other columns
        # remain the exact same native measurements as the first pass.
        if kind.name not in IQ:
            continue
        policy = dict(policies[kind.name][key], expired=None)
        torch.cuda.manual_seed(int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
        parts, accepted = [], 0
        for tile in w.split(tile_size(w.shape[1])):
            y, raw, stats, _ = encode(tile, h, z, int(kind.name[2]), policy,
                                      validation=x[iq.SAMPLES:])
            iq.unpack_check(raw, y, kind)
            accepted += int(stats[2])
            parts.append(y)
        mse = (x @ (torch.cat(parts)-w).to(x.dtype).T).float().square().mean(1)
        err = (mse/(denom+.025*power)).clamp(max=4)
        train = err[:iq.SAMPLES]
        measured["types"][kind.name] = dict(train=float(train.mean()),
            validation=float(err[iq.SAMPLES:].mean()), nmse=float(mse[:iq.SAMPLES].mean()/power),
            accepted_rows=accepted, steps=policy["steps"], choices=policy["choices"])
        measured["train_batches"][i] = train.view(-1,iq.SAMPLES_PER_WINDOW).mean(1).cpu().tolist()
    return measured


def _run_layer(rows, policies):
    import iq31 as iq
    import torch
    with torch.inference_mode():
        act = iq.get_act(rows[0]["layer"])
        axes = {}
        measured = []
        for row in rows:
            group = row["branch"]
            if group not in axes:
                axes[group] = iq.imp_x(act, group)
            measured.append(_matrix(iq, row, axes[group], policies))
        return measured


def second_pass(folder, rows, mode, job=None):
    if mode not in ("balanced", "high"):
        raise ValueError("Invalid guarded measurement mode")
    policies = schedules(rows, mode)
    fingerprint = hashlib.sha256()
    for filename in ("quant_joint.py", "quant_measure.py"):
        fingerprint.update(Path(__file__).with_name(filename).read_bytes())
    fingerprint.update(json.dumps([VERSION,mode,rows,policies],sort_keys=True).encode())
    digest = fingerprint.hexdigest()
    if job and job.state.get("measurement_digest",digest) != digest:
        raise ValueError("민감도 측정 설정 또는 Fast 기록이 변경되었습니다.")
    if job and "measurement_digest" not in job.state:
        job.save("GSQ · second pass", measurement_digest=digest)
    measured = []
    fast_time = (folder/"sensitivity.json").stat().st_mtime_ns
    hits = 0
    print(f"GSQ · 2/2 · Fast ↔ {mode} · train + validation NMSE", flush=True)
    for layer in sorted({r["layer"] for r in rows}):
        batch = [r for r in rows if r["layer"] == layer]
        path = _path(folder, f"guard-{mode}-{layer:02}.json")
        payload = {}
        if path.exists() and path.stat().st_mtime_ns >= fast_time:
            payload = json.loads(path.read_bytes())
        if (payload.get("digest") == digest and
                [r["name"] for r in payload["rows"]] == [r["name"] for r in batch]):
            hits += len(batch)
        else:
            payload = dict(digest=digest, rows=_run_layer(batch, policies))
            _json(path, payload)
            print(f"GSQ · second pass {len(measured)+len(batch)}/{len(rows)}", flush=True)
        measured.extend(payload["rows"])
    if [r["name"] for r in measured] != [r["name"] for r in rows]:
        raise ValueError("Guarded measurement order mismatch")
    accepted = sum(r["types"][f]["accepted_rows"] for r in measured for f in IQ)
    total = len(IQ) * sum(r["rows"] for r in rows)
    info = dict(version=VERSION, mode=mode, sha256=digest, matrices=len(rows),
                remeasured_formats=list(IQ), accepted_rows=accepted, fast_rows=total-accepted)
    print(f"GSQ · 2/2 · {len(rows)} matrices · cached {hits} · {accepted}/{total} IQ rows improved", flush=True)
    return measured, policies, info
