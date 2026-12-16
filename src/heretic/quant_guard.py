# SPDX-License-Identifier: AGPL-3.0-or-later
"""Quality policy shared by the sensitivity pass, encoder, RCO and publication."""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict

VERSION = "guard-v1"
WEIGHTS = dict(kl=.45, p95=.15, disagreement=.30, hidden_nmse=.10)
PROJECTIONS = (".self_attn.o_proj.weight", ".mlp.down_proj.weight")


def metrics_vector(quality, *, selection):
    from .quant_selection import _valid

    m = (quality["selection"] if selection else quality)["metrics"]
    if not _valid(m):
        raise ValueError("Invalid quality measurements")
    field = "selection_hidden_state_nmse" if selection else "hidden_state_nmse"
    values = [r[field] for r in quality["layers"]]
    if not values or any(not math.isfinite(v) or v < 0 for v in [m["kl_p95"], *values]):
        raise ValueError("Invalid KL P95 or layer NMSE")
    return (m["kl_divergence"], m["kl_p95"], 1 - m["top1_matches"]/m["positions"],
            math.fsum(values)/len(values))


def rank(quality):
    # Bound unbounded errors. The answer disagreement rate is already in [0,1].
    kl, tail, miss, drift = metrics_vector(quality, selection=True)
    score = (WEIGHTS["kl"] * kl/(1+kl) + WEIGHTS["p95"] * tail/(1+tail)
             + WEIGHTS["disagreement"] * miss + WEIGHTS["hidden_nmse"] * drift/(1+drift))
    return score, kl, tail, miss, drift


def promotion(candidate, incumbent, *, strict):
    """Compare only selection ranks. Both Fast heads seed the same search."""
    if incumbent is None:
        return True, []
    if not strict:
        return candidate < incumbent, []
    if len(candidate) != 5 or len(incumbent) != 5:
        raise ValueError("Expected a composite score and four selection metrics.")
    regressions = [key for key, old, new in zip(WEIGHTS, incumbent[1:], candidate[1:], strict=True)
                   if new > old + 1e-9]
    return candidate[0] < incumbent[0] and not regressions, regressions


def report_gate(before, after):
    # Never use the report set for search or to pick between intermediate steps.
    for key in ("schema", "source_dtype", "evaluation", "input_set", "token_ids_sha256"):
        if not before.get(key) or before[key] != after[key]:
            raise ValueError("Different report data or evaluation protocol")
    if (before["schema"] != 2 or len(before["layers"]) != len(after["layers"])
            or before["metrics"]["positions"] != after["metrics"]["positions"]):
        raise ValueError("Different report layout")
    old, new = (metrics_vector(q, selection=False) for q in (before, after))
    regressions = [k for k,a,b in zip(WEIGHTS, old, new) if b > a + 1e-9]
    return dict(previous=dict(zip(WEIGHTS, old)), candidate=dict(zip(WEIGHTS, new)),
                regressions=regressions, passed=not regressions)


def compare_files(result, identity, items, *, remeasure=None):
    """Only compare cataloged GGUFs for the same merged weights and actual payload."""
    checks = []
    for item, path, meta in items:
        if (meta.get("signature") != identity["signature"]
                or meta.get("tokenizer") != identity["tokenizer"]
                or not (math.isclose(meta.get("actual_bpw", -1), result["actual_bpw"],
                                     rel_tol=0, abs_tol=1e-6)
                        or (meta.get("target_bpw") == result.get("target_bpw") is not None
                            and abs(meta.get("actual_bpw",-1) - result["actual_bpw"]) < .001))):
            continue
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError(f"기존 GGUF 해시 불일치 · {path.name}")
        previous = meta.get("quality") or {}
        legacy = (remeasure is not None and previous.get("input_set") == "quality_data31.REPORT"
                  and previous.get("sequences") == 24)
        if legacy:
            previous = remeasure(item, path)
        try:
            check = report_gate(previous, result["quality"])
            if legacy:
                check.update(remeasured=True, token_ids_sha256=previous["token_ids_sha256"])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            # Fail closed for replacement, but still allow an explicit separate copy.
            check = dict(passed=False, regressions=[], reason="incompatible_evaluation")
        checks.append(dict(id=item["id"], name=path.name, sha256=meta["sha256"], **check))
    return dict(checked=checks, passed=all(c["passed"] for c in checks))


def publish_allowed(result, job, work, *, separate, remeasure=None):
    from .quantization import models
    from .quant_resume import _json

    gate = compare_files(result, job.state["identity"], models(), remeasure=remeasure)
    gate["separate"] = separate
    result["same_bpw_comparison"] = gate
    if gate["checked"]:
        log = work / f"quality-{job.key}.json"
        if log.resolve() != log:
            raise ValueError("Invalid quality report path")
        _json(log, dict(guard=VERSION, quality=gate, selection=result["plan_selection"]))
        print(f"GGUF · 동일 BPW 완성본 {len(gate['checked'])}개 비교 · {log}", flush=True)
        if not gate["passed"]:
            print("GGUF · 기존 완성본 유지 · " + ("요청한 별도 파일 저장" if separate else "품질 하락으로 저장 생략"), flush=True)
    return separate or gate["passed"]


def precision_floors(rows, formats, cost, allowed, cap_bytes):
    """Reserve a quarter of discretionary bytes, after all mandatory floors.

    Rank projection upgrades by reduction in measured error per byte. Buy one
    affordable upgrade per family first, then pool the remaining allowance.
    """
    minimum = allowed.argmax(axis=1)
    spare = int(cap_bytes) - sum(int(cost[i, j]) for i, j in enumerate(minimum))
    groups = defaultdict(list)
    # Keep the IQ2_S → IQ3_S sensitivity comparison. Charge the entire
    # upgrade from the cheapest admissible type, including on the wide grid.
    wide = "IQ1_S" in formats
    upper = formats.index("IQ3_S") if wide else 1
    for i, row in enumerate(rows):
        name = row["name"]
        family = next((f for f in PROJECTIONS if name.endswith(f)), None)
        if family is None or minimum[i] != 0:
            continue
        lo, hi = ("IQ2_S" if wide else formats[0]), formats[upper]
        a, b = (row["types"][k] for k in (lo, hi))
        size = int(cost[i,upper]-cost[i,0])
        benefit = (.7*(a["validation"]-b["validation"]) + .3*(a["nmse"]-b["nmse"]))
        if size > 0 and benefit > 0:
            groups[family].append((-benefit*row["influence"]*row["n"]**.7/size, name, size))
    ordered = sorted(v for g in groups.values() for v in g)
    floors = {}
    spent = 0
    if len(groups) == 2:
        pair = min(((a,b) for a in groups[PROJECTIONS[0]] for b in groups[PROJECTIONS[1]]
                    if a[2]+b[2] <= spare), key=lambda p:p[0][0]+p[1][0], default=())
        for _, name, size in sorted(pair):
            floors[name] = formats[upper]
            spent += size
    if not floors:
        for _, name, size in ordered:
            if size <= spare:
                floors[name] = formats[upper]
                spent = size
                break
    left = spare//4 - spent
    for _, name, size in ordered:
        if name not in floors and size <= left:
            floors[name] = formats[upper]
            left -= size
    if not floors:
        return floors

    # The new minima must preserve the largest reachable native block budget,
    # even for a manual target very close to the embedding + matrix minimum.
    deltas = cost - cost[range(len(rows)), minimum][:, None]
    unit = math.gcd(*(int(v) for v in deltas.flat))
    limit = (1 << (spare // unit + 1)) - 1
    options = [[(j, int(d) // unit) for j, (d, ok) in enumerate(zip(ds, mask)) if ok and d <= spare]
               for ds, mask in zip(deltas, allowed)]

    def reachable(protected):
        bits = 1
        for r, shifts in zip(rows, options):
            start = upper if r["name"] in protected else 0
            expanded = 0
            for level, shift in shifts:
                if level >= start:
                    expanded |= bits << shift
            bits = expanded & limit
        return bits.bit_length()

    full = reachable({})
    if reachable(floors) != full:
        # Remove the lowest-priority protections first. Feasibility is monotone.
        names = list(floors)
        lo, hi = 0, len(names)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if reachable(set(names[:mid])) == full:
                lo = mid
            else:
                hi = mid
        floors = {k: floors[k] for k in names[:lo]}
    return floors
