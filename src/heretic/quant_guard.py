# SPDX-License-Identifier: AGPL-3.0-or-later
"""Quality policy shared by the sensitivity pass, encoder, RCO and publication."""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict

VERSION = "guard-v1"
# Stored independently of the measurement recipe. Never reinterpret a running
# job or replay an earlier search under a new acceptance rule.
ACCEPTANCE = "bounded-v1"
OUTPUT_FIRST = "output-first-v2"
POLICIES = (ACCEPTANCE, OUTPUT_FIRST)
LIMITS = dict(kl=.001, p95=.005, disagreement=.001)
MIN_GAIN = .01
JOINT_GAIN = .02
EPS = 1e-12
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


def score_vector(values, *, policy=ACCEPTANCE):
    # Bound unbounded errors. The answer disagreement rate is already in [0,1].
    kl, tail, miss, drift = values
    if policy == OUTPUT_FIRST:
        # A monotone scalar for RCO feedback, never a vote to overrule
        # either primary metric. Use output_check for every promotion.
        return .5*(kl/(1+kl)+miss), kl, tail, miss, drift
    score = (WEIGHTS["kl"] * kl/(1+kl) + WEIGHTS["p95"] * tail/(1+tail)
             + WEIGHTS["disagreement"] * miss + WEIGHTS["hidden_nmse"] * drift/(1+drift))
    return score, kl, tail, miss, drift


def rank(quality, *, policy=ACCEPTANCE):
    return score_vector(metrics_vector(quality, selection=True), policy=policy)


def output_check(candidate, reference):
    """Require Pareto improvement in mean KL and Top-1, then break exact ties."""
    if any(len(v) != 5 or any(not math.isfinite(x) or x < 0 for x in v) or v[3] > 1
           for v in (candidate, reference)):
        raise ValueError("Invalid output comparison")
    delta = {key: new-old for key, old, new in zip(WEIGHTS, reference[1:], candidate[1:], strict=True)}
    worse = [k for k,v in delta.items() if v > 0]
    reasons = [k for k in ("kl", "disagreement") if delta[k] > 0]
    criterion = "kl_and_top1"
    if delta["kl"] == delta["disagreement"] == 0:
        criterion = "p95" if delta["p95"] else "hidden_nmse"
        if delta[criterion] >= 0:
            reasons.append(criterion if delta[criterion] else "tie")
    return dict(passed=not reasons, criterion=criterion, delta=delta,
                reasons=reasons, regressions=worse)


def bounded_check(candidate, reference):
    """Both arguments contain the composite score followed by four errors."""
    if any(len(v) != 5 or any(not math.isfinite(x) or x < 0 for x in v) or v[3] > 1
           for v in (candidate, reference)):
        raise ValueError("Invalid quality rank")
    delta = {key: new-old for key, old, new in
             zip(WEIGHTS, reference[1:], candidate[1:], strict=True)}
    worse = [key for key, value in delta.items() if value > EPS]
    reasons = [key for key, cap in LIMITS.items() if delta[key] > cap + EPS]
    if delta["hidden_nmse"] > EPS:
        reasons.append("hidden_nmse")
    if candidate[0] >= reference[0]:
        reasons.append("score")
    # Top-1 here is a fraction. Never round to a whole allowed miss.
    joint = "disagreement" in worse and ("kl" in worse or "p95" in worse)
    minimum = JOINT_GAIN if joint else MIN_GAIN if any(k in LIMITS for k in worse) else 0.
    gain = -delta["hidden_nmse"] / reference[-1] if reference[-1] else None
    if minimum and (gain is None or gain + EPS < minimum):
        reasons.append("nmse_gain")
    return dict(passed=not reasons, reasons=reasons, regressions=worse, delta=delta,
                nmse_gain=gain, required_gain=minimum, score_delta=candidate[0]-reference[0])


def bounded_promotion(candidate, incumbent, initial, *, policy=ACCEPTANCE):
    if incumbent is None:
        return dict(passed=True, relaxed=False, checks={})
    check = output_check if policy == OUTPUT_FIRST else bounded_check
    checks = dict(incumbent=check(candidate, incumbent), initial=check(candidate, initial))
    passed = all(c["passed"] for c in checks.values())
    return dict(passed=passed, relaxed=passed and any(c["regressions"] for c in checks.values()),
                checks=checks)


def needs_initial_report(plan):
    if plan.get("acceptance_policy") == OUTPUT_FIRST:
        return any(row.get("promoted") for row in plan["candidates"][1:])
    return any(row.get("acceptance", {}).get("relaxed")
               or (row.get("promoted") and row.get("full_blocks", 0))
               for row in plan["candidates"])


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


def report_gate(before, after, *, bounded=False, policy=ACCEPTANCE):
    # Never use the report set for search or to pick between intermediate steps.
    for key in ("schema", "source_dtype", "evaluation", "input_set", "token_ids_sha256"):
        if not before.get(key) or before[key] != after[key]:
            raise ValueError("Different report data or evaluation protocol")
    if (before["schema"] != 2 or len(before["layers"]) != len(after["layers"])
            or before["metrics"]["positions"] != after["metrics"]["positions"]):
        raise ValueError("Different report layout")
    old, new = (metrics_vector(q, selection=False) for q in (before, after))
    if bounded:
        compare = output_check if policy == OUTPUT_FIRST else bounded_check
        check = compare(score_vector(new,policy=policy), score_vector(old,policy=policy))
        return dict(previous=dict(zip(WEIGHTS, old)), candidate=dict(zip(WEIGHTS, new)),
                    policy=policy, **check)
    regressions = [k for k,a,b in zip(WEIGHTS, old, new) if b > a + 1e-9]
    return dict(previous=dict(zip(WEIGHTS, old)), candidate=dict(zip(WEIGHTS, new)),
                regressions=regressions, passed=not regressions)


def compare_files(result, identity, items, *, remeasure=None, bounded=False, policy=ACCEPTANCE):
    """Keep comparisons local to the preset, merged weights and payload."""
    checks = []
    mode = result.get("quality_mode")
    for item, path, meta in items:
        # A stage snapshot is not a previous final export. It has its own
        # explicit repair comparison if the user selects it as an input.
        if meta.get("stage_archive"):
            continue
        if mode is not None and meta.get("quality_mode") != mode:
            continue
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
        from .quant_bench_data import VERSION as benchmark_version
        legacy = remeasure is not None and (
            (previous.get("input_set") == "quality_data31.REPORT" and previous.get("sequences") == 24)
            or (result["quality"].get("input_set") == benchmark_version+".REPORT"
                and previous.get("input_set") == "quant_examples.aligned-v1.REPORT"
                and previous.get("sequences") == 128))
        if legacy:
            previous = remeasure(item, path)
        try:
            options = {"policy":policy} if bounded else {}
            check = report_gate(previous, result["quality"], bounded=bounded, **options)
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

    policy = job.state.get("acceptance_policy")
    bounded = policy in POLICIES
    # Saving a rejected stage for inspection must not create a new baseline
    # against which this very same job's incumbent can be rejected.
    existing = (item for item in models()
                if (item[2].get("plan_selection") or {}).get("stage_job") != job.key)
    gate = compare_files(result, job.state["identity"], existing, remeasure=remeasure,
                         bounded=bounded, policy=policy)
    if bounded:
        plan = result["plan_selection"]
        if needs_initial_report(plan):
            # Use held-out answers only once the winning bytes are sealed.
            gate["initial"] = report_gate(plan["initial_report"], result["quality"], bounded=True, policy=policy)
            gate["passed"] &= gate["initial"]["passed"]
    gate["separate"] = separate
    gate["quality_mode"] = result.get("quality_mode")
    result["same_bpw_comparison"] = gate
    if gate["checked"] or "initial" in gate:
        log = work / f"quality-{job.key}.json"
        if log.resolve() != log:
            raise ValueError("Invalid quality report path")
        _json(log, dict(guard=policy if bounded else VERSION,
                        quality=gate, selection=result["plan_selection"],
                        final_plan=result.get("plan"), final_types=result.get("types")))
        print(f"GGUF · 독립 평가 · 동일 품질 모드 및 BPW 완성본 {len(gate['checked'])}개"
              f"{' + 최초 후보' if 'initial' in gate else ''} · {log}", flush=True)
        if not gate["passed"]:
            print("GGUF · 독립 평가 기준 미충족 · 저장 여부 확인 필요", flush=True)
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
