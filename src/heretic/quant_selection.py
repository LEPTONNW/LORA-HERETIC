# SPDX-License-Identifier: AGPL-3.0-or-later
"""Choose an encoded plan on development answers, then gate replacement on separate answers."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from contextlib import ExitStack


def _valid(metrics):
    n = metrics["positions"]
    hits = metrics["top1_matches"]
    kl = metrics["kl_divergence"]
    return (isinstance(n,int) and n>0 and isinstance(hits,int) and 0<=hits<=n
            and math.isfinite(kl) and kl>=0 and metrics["vocabulary"]==262144
            and metrics["kl_direction"]=="source || gguf" and metrics["unit"]=="nats"
            and math.isclose(metrics["top1_agreement_pct"],100.*hits/n,abs_tol=1e-9))


def summary(quality):
    return {key:quality[key] for key in ("schema","source_files","source_dtype","evaluation",
                                        "input_set","token_ids_sha256","device","metrics")}


def improved(old, new):
    """Scores are comparable only when both passes used the exact same answer mask."""
    if (old["schema"] != 2 or not old["token_ids_sha256"]
            or any(old[key] != new[key] for key in summary(old) if key != "metrics")):
        return False
    a, b = old["metrics"], new["metrics"]
    if not (_valid(a) and _valid(b) and a["positions"]==b["positions"]):
        return False
    gain = a["kl_divergence"]-b["kl_divergence"]
    hits = b["top1_matches"]-a["top1_matches"]
    return gain >= 0 and hits >= 0 and (gain >= 1e-6 or hits > 0)


def replacement_allowed(result, key):
    repair = result["repair"]
    gate = repair["comparison"]
    return (repair["previous_id"]==key and gate["accepted"] is True
            and gate["candidate"]==summary(result["quality"])
            and improved(gate["previous"],gate["candidate"]))


def selection_key(quality):
    # No final-report fields enter the choice. Prefer smaller KL, then more
    # matches and less accumulated drift when the first two measures tie.
    metrics = quality["selection"]["metrics"]
    if not _valid(metrics):
        raise ValueError("Invalid plan selection measurements")
    drift = sum(v["selection_hidden_state_nmse"] for v in quality["layers"])/len(quality["layers"])
    if not math.isfinite(drift):
        raise ValueError("Invalid candidate layer measurements")
    return metrics["kl_divergence"], -metrics["top1_matches"], drift


def _publish_bytes(candidate, path, profile, result):
    import export31
    # Close-on-delete scratch handles are never renamed into the catalog.
    candidate.seek(0)
    size = os.fstat(candidate.fileno()).st_size
    digest = hashlib.sha256()
    print(f"GGUF · 선택한 파일 저장 중 · {size/2**30:.2f} GiB",flush=True)
    with path.open("xb") as output:
        while chunk := candidate.read(16*2**20):
            digest.update(chunk)
            output.write(chunk)
        output.flush()
        os.fsync(output.fileno())
    if path.stat().st_size != size or export31.inspect(path,profile)["plan"] != result["plan"]:
        raise ValueError("GGUF publication mismatch")
    print("GGUF · 저장한 파일 SHA-256 대조 중",flush=True)
    check = hashlib.sha256()
    with path.open("rb") as saved:
        while chunk := saved.read(16*2**20):
            check.update(chunk)
    if check.digest() != digest.digest():
        raise ValueError("Saved GGUF checksum mismatch")
    result["sha256"] = digest.hexdigest()


def choose(tmp, profile, name, work, *, prior=None, repair=None, baseline=None,
           quality_mode="fast", started=None, reference=None):
    import dense31 as d
    import export31
    from quality_data31 import GSQ_STEPS, REFIT_STEPS
    from .quant_report import quality_report
    from .quant_repair import refine
    from .quantization import RCO, current_plan
    from .quant_budget import check_iq2_plan

    mixed = profile in RCO
    if mixed and not current_plan(work/f"plan-{profile}.json", profile):
        raise ValueError("RCO 배정 기준이 바뀌었습니다. 양자화를 다시 시작하세요.")
    plan = json.loads((work/f"plan-{profile}.json").read_bytes()) if mixed else None
    plans = [("balanced" if mixed else "fixed",plan)]
    if mixed and "alternative" in plan:
        plans.append(("development",plan["alternative"]))
    if mixed or repair:
        capture = json.loads((d.work/"capture.json").read_bytes())
        calibration = dict(capture,cache_id=d.work.name,gsq_steps=GSQ_STEPS,
                           repair_steps=REFIT_STEPS if repair else None,
                           rco_steps=plan["rco_steps"] if mixed else None)
    size = plan["bytes"] if mixed else prior["size"]
    if shutil.disk_usage(work).free < 2*size+256*2**20:
        raise OSError("후보 비교와 저장에 GGUF 두 개 분량의 임시 여유 공간이 필요합니다.")

    search = None
    if quality_mode != "fast":
        import allocate31
        from .quant_search import Search

        # Manual BPW plans share the original measurement table. Repairs have
        # their own updated table. Never reuse a historical allocation by name.
        source = work if repair else d.work
        rows = json.loads((source / "sensitivity.json").read_bytes())
        search = Search(quality_mode, started if started is not None else time.monotonic(),
                        rows, plan, allocate31.solve)
        plans = search.propose()
        calibration["sensitivity_gsq_steps"] = calibration.pop("gsq_steps")
        calibration["cached_plan_steps"] = calibration.pop("rco_steps")
        if reference is None:
            reference = {}
    options = []
    records = []
    shared = None
    with ExitStack() as stack:
        for tag, layout in plans:
            begin = time.monotonic()
            control = bool(search and search.raw)
            limit = search.config["proposals"] if search else len(plans)
            index = len(search.history) + 1 if search else len(records) + 1
            step = "control" if control else f"{index}/{limit}"
            print(f"GGUF · {quality_mode} · {tag} · {step}",flush=True)
            # Windows reserves the scratch path and removes it on last handle close.
            # GGUFReader / NumPy use the open file itself, never a second open by path.
            handle = stack.enter_context(tempfile.NamedTemporaryFile(
                mode="w+b",dir=work,prefix="candidate-",suffix=".gguf",delete=True))
            result = export31.write_candidate(handle,profile,name,plan=layout,
                                               reuse=options[0][1] if options else None, tuning=search)
            if search and layout["bytes"] != plan["bytes"]:
                raise ValueError("Search changed the requested GGUF payload budget")
            if repair and not control:
                details = copy.deepcopy(repair)
                refine(handle,profile,details,shared=shared)
                handle.flush()
                os.fsync(handle.fileno())
                result = export31.inspect(handle,profile)
                details["changed_formats"] = {
                    k:[prior["plan"][k],v] for k,v in result["plan"].items() if prior["plan"][k]!=v}
                result["repair"] = details
            if search:
                previous = options[0][2]["iq_refinement"] if options else {}
                result["iq_refinement"] = {
                    key: row for key, row in {**previous, **search.audit}.items()
                    if result["plan"].get(key) in ("IQ2_S","IQ3_S") and "tile_steps" in row}
            if profile == "IQ2_S_M":
                floors = check_iq2_plan(result["plan"], gguf=True)
                result["precision_floor"] = dict(layers=list(range(52,60)), minimum_formats=floors,
                                                 allocator_signature=plan["allocator_signature"])
            eval_started = time.monotonic()
            quality = quality_report(handle,label=tag,reference=reference)
            result["quality"] = quality
            rank = selection_key(quality)
            selection = quality["selection"]
            if records and selection["token_ids_sha256"] != records[0]["token_ids_sha256"]:
                raise ValueError("Candidate selection inputs changed")
            records.append(dict(selection,tag=tag,mean_hidden_nmse=rank[-1],
                                actual_bpw=result["actual_bpw"],types=result["types"]))
            elapsed = time.monotonic()-begin
            records[-1].update(seconds=round(elapsed,3), eligible=not control)
            if search:
                from .quant_search import fingerprint
                records[-1].update(plan_sha256=fingerprint(layout), proxy=layout["objective"],
                                   allocation_origin=layout.get("origin", "development_dp"),
                                   report_metrics=quality["metrics"])
                if control:
                    records[-1]["purpose"] = "unrefined IQ control"
                search.observe(layout, rank, quality, elapsed, time.monotonic()-eval_started)
            # At most two scratch GGUFs, even for a long feedback sequence.
            if control or (options and rank >= options[0][0]):
                handle.close()
            else:
                if options:
                    options.pop()[1].close()
                options.append((rank,handle,result,tag))
                if repair:
                    shared = {row["name"]:row for row in details["remeasured"]}
            print(f"GGUF · {tag} · selection KL {rank[0]:.6f} · "
                  f"top-1 {selection['metrics']['top1_agreement_pct']:.2f}%",flush=True)

        _, winner, result, tag = options[0]
        result["plan_selection"] = dict(selected=tag,candidates=records,
                                         order=["kl_asc","top1_desc","mean_hidden_nmse_asc"])
        if search:
            result["plan_selection"]["search"] = search.summary()
            calibration["rco_steps"] = sum(x.get("steps",0) for x in search.runs)
            print(f"GGUF · {quality_mode} · {search.done} · {len(records)} measurements",flush=True)
        if mixed or repair:
            result["calibration"] = calibration
        if mixed:
            print(f"RCO · selected {tag} · {result['actual_bpw']:.6f} bpw",flush=True)
        if repair:
            before, after = summary(baseline), summary(result["quality"])
            gate = dict(previous=before,candidate=after,accepted=improved(before,after))
            result["repair"]["comparison"] = gate
            d.savejson(work/"comparison.json",dict(previous_id=prior["id"],comparison=gate,
                                                   plan_selection=result["plan_selection"]))
            a,b = before["metrics"],after["metrics"]
            print(f"GGUF · KL {a['kl_divergence']:.6f} → {b['kl_divergence']:.6f} · "
                  f"top-1 {a['top1_agreement_pct']:.2f}% → {b['top1_agreement_pct']:.2f}%",flush=True)
            if not replacement_allowed(result,prior["id"]):
                print(f"기존 GGUF와 JSON 유지 · 개선 기준 미충족 · {work/'comparison.json'}",flush=True)
                return None
        _publish_bytes(winner,tmp,profile,result)
        return result
