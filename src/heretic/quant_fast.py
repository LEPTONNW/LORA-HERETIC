# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fast IQ row comparison and two equal-byte decoder proposals."""
from __future__ import annotations

import ctypes
import math

from . import quant_gemma as gemma
from . import quant_depth as depth
from .quant_policy import compare_fast


EXTRA = ("fast_drift", "fast_tail")


def _weights(rows, chosen, drift, *, tail):
    """Prioritize sudden layer drift or matrices with concentrated calibration errors."""
    if not drift or not all(math.isfinite(v) and v >= 0 for v in drift):
        raise ValueError("Invalid Fast selection drift")
    peak = max(drift) or 1.
    out = []
    for row in rows:
        key, i = row["name"], row["layer"]
        if key == gemma.HEAD:
            out.append(1.)
            continue
        jump = max(0., drift[i] - (drift[i-1] if i else 0.)) / peak
        if not tail:
            out.append(1. + 1.5*jump + .5*drift[i]/peak)
            continue
        fmt = chosen[key]
        index = list(row["types"]).index(fmt)
        bins = sorted(row["train_batches"][index])
        mean = max(1e-12, math.fsum(bins)/len(bins))
        p95 = bins[math.ceil(.95*len(bins))-1]
        risk = max(p95, row["types"][fmt]["validation"]) / mean
        out.append(1. + min(2., max(0., risk-1.)) + .25*jump)
    return out


def head_plans(plan, winning_head, *, q4_first=False):
    """Leave the cached allocation in its original order. Only change evaluation order."""
    candidates = gemma.fast_plans(plan, winning_head)
    if q4_first:
        pair = [next(candidates), next(candidates)]
        if {layout["embedding_type"] for _,layout in pair} != set(gemma.HEADS):
            raise ValueError("Incomplete tied embedding comparison")
        yield from sorted(pair, key=lambda pair: pair[1]["embedding_type"] != "Q4_K")
    yield from candidates


def plans(plan, winner, rows=None, solve=None, *, q4_first=False):
    """Yield candidates lazily. The caller keeps one incumbent and one scratch file."""
    # winner() returns (head format, selection-only layer NMSE, use_imatrix).
    yield from head_plans(plan, lambda: winner()[0], q4_first=q4_first)
    if not compare_fast():
        return
    head, drift, weighted = winner()
    seed = next(p for p in (plan, plan["alternative"]) if p["embedding_type"] == head)
    seen = {tuple(sorted(seed["plan"].items()))}
    for n, tag in enumerate(EXTRA, 1):
        # Use the same Fast measurement table in Fast and all higher presets.
        # Neither proposal may depend on the report answers or the HQ remeasurement.
        weights = _weights(rows, seed["plan"], drift, tail=n == 2)
        search = dict(records=rows, weights=weights, expired=lambda: False, steps=0,
                      round_no=n, embedding_type=head, projection_floors=plan["projection_floors"])
        allocation = solve(plan["profile"], plan["target"], search=search)
        for name in ("best", "initial", "final", "checkpoint"):
            candidate = allocation.get(name)
            if not candidate:
                continue
            key = tuple(sorted(candidate["plan"].items()))
            if key in seen:
                continue
            if candidate["bytes"] != seed["bytes"] or candidate["plan"][gemma.HEAD] != head:
                raise ValueError("Fast proposal changed the byte budget or shared embedding")
            seen.add(key)
            yield tag, dict(candidate, fast_variant=tag, embedding_imatrix=weighted)
            break
        else:
            print(f"GGUF · {tag} · 동일 배정 생략", flush=True)
    if "depth_edited" not in plan:
        return
    # Both extra proposals use the same winning head, independent of report scores.
    for n, tag in enumerate(depth.TAGS, 1):
        floors, targets = depth.proposal(rows, plan["projection_floors"], drift,
                                        set(plan["depth_edited"]), wide=n==2,
                                        profile=plan["profile"], target=plan["target"])
        search = dict(records=rows, weights=[1.]*len(rows), expired=lambda: False,
                      steps=0, round_no=len(EXTRA)+n, embedding_type=head,
                      projection_floors=floors, depth_target=targets)
        candidate = solve(plan["profile"], plan["target"], search=search)["initial"]
        key = tuple(sorted(candidate["plan"].items()))
        if key in seen:
            continue
        seen.add(key)
        if candidate["bytes"] != seed["bytes"] or candidate["plan"][gemma.HEAD] != head:
            raise ValueError("Depth proposal changed the byte budget or shared embedding")
        stats = depth.summary(candidate["matrix_bytes"], rows)
        print(f"GGUF · {tag} · MLP bpw " +
              " / ".join(f"{stats[f'mlp_q{i}']:.3f}" for i in range(1,5)) +
              f" · K {stats['attn_k']:.3f} · O {stats['attn_output']:.3f}",flush=True)
        yield tag, dict(candidate, fast_variant=tag, embedding_imatrix=weighted,
                        depth_stats=stats, origin=depth.recipe(plan["profile"], plan["target"]))


def native_rows(w, h, kind):
    """Encode the same BF16 tile with the packaged GGML and decode its exact bytes."""
    import numpy as np
    import torch
    from native31 import encode_xs, importance, library

    if kind.name not in ("IQ2_S", "IQ3_S") or w.ndim != 2 or w.shape[1] % 256:
        raise ValueError("Unsupported Fast comparison tile")
    rows, cols = w.shape
    width = 82 if kind.name == "IQ2_S" else 110
    weights = importance(h)
    raw = memoryview(w.to(device="cpu", dtype=torch.bfloat16).contiguous()
                     .view(torch.uint8).numpy()).cast("B")
    # Codebook initialization uses LLVM OpenMP, incompatible with PyTorch's
    # Intel OpenMP. Use the existing persistent CPU worker and its bounded pool.
    packed = encode_xs(raw, rows, cols, kind, weights).reshape(-1, width)
    if packed.dtype != np.uint8 or len(packed)*256 != w.numel():
        raise ValueError("Incomplete native IQ tile")
    decoded = np.empty((rows, cols), dtype=np.float32)
    decode = getattr(library(), "dequantize_row_" + kind.name.lower())
    decode.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
    decode.restype = None
    decode(packed.ctypes.data, decoded.ctypes.data, decoded.size)
    return torch.from_numpy(decoded).to(w.device), torch.from_numpy(packed).to(w.device)


def compete(w, h, z, validation, kind, custom, *, pack):
    """Choose entire encoded rows. Reject ties and one-sided improvements."""
    import torch
    from .quant_joint import choose_rows

    if validation is None or not len(validation):
        raise ValueError("Fast comparison needs held-out activations")
    base, raw, stats = custom
    proposed, other = native_rows(w, h, kind)
    mask, before, after = choose_rows(w, base, proposed, h, z, validation)
    selected = torch.where(mask[:, None], proposed, base)
    packed = None
    if pack:
        if other.shape != raw.shape or raw.dtype != other.dtype:
            raise ValueError("IQ encoders returned different row layouts")
        packed = torch.where(mask[:, None], other.reshape(len(w), -1),
                             raw.reshape(len(w), -1)).reshape_as(raw)
    # Keep legacy code-search counters separate from native replacement counts.
    return selected, packed, torch.stack((stats[0], after.sum(), stats[2], stats[3],
                                           mask.sum(), before.sum()))
