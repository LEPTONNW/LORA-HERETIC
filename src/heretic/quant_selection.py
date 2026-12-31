# SPDX-License-Identifier: AGPL-3.0-or-later
"""Choose an encoded plan on the selection split, then gate replacement on the report split."""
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


def report_snapshot(quality):
    # Keep just the held-out measurements needed for publication and re-check.
    return dict(summary(quality), layers=[
        dict(hidden_state_nmse=x["hidden_state_nmse"]) for x in quality["layers"]])


def comparable(old, new):
    """Both passes must contain valid scores on the same token positions."""
    if (old["schema"] != 2 or not old["token_ids_sha256"]
            or any(old[key] != new[key] for key in summary(old) if key != "metrics")):
        return False
    a, b = old["metrics"], new["metrics"]
    return _valid(a) and _valid(b) and a["positions"] == b["positions"]


def improved(old, new):
    if not comparable(old, new):
        return False
    a, b = old["metrics"], new["metrics"]
    gain = a["kl_divergence"]-b["kl_divergence"]
    hits = b["top1_matches"]-a["top1_matches"]
    return gain >= 0 and hits >= 0 and (gain >= 1e-6 or hits > 0)


def kl_selection_check(job, parent, candidate):
    """Stage 06 compares the encoded GGUF with the sealed 05 winner only."""
    from .quant_bench import _check_split
    from .quant_bench_data import BUDGET, LIMIT, VERSION

    before, after = parent["selection"], candidate["selection"]
    for selection in (before, after):
        if (selection["input_set"] != VERSION + ".SELECTION"
                or selection["input_tokens"] != BUDGET
                or selection["sequence_length"] != LIMIT
                or selection["sequences"] != len(job.benchmark[0]["SELECTION"])):
            raise ValueError("RCO 06 requires the full SELECTION benchmark")
        _check_split(job, "SELECTION", selection["token_ids_sha256"], selection["metrics"])
    # The two suites have different numbers of sequences. Compare exact
    # integer matches on the same SELECTION positions, never rounded percent.
    a, b = before["metrics"], after["metrics"]
    kl = b["kl_divergence"] - a["kl_divergence"]
    hits = b["top1_matches"] - a["top1_matches"]
    regressions = (["kl"] if kl > 0 else []) + (["top1"] if hits < 0 else [])
    reasons = ["tie"] if kl == 0 and hits == 0 else regressions
    check = dict(passed=not reasons, criterion="strict_kl_and_top1",
                 delta=dict(kl=kl, top1_matches=hits), reasons=reasons,
                 regressions=regressions)
    return dict(passed=not reasons, relaxed=False, checks=dict(incumbent=check),
                split="SELECTION", parent_sha256=job.state["digest"])


def _recheck_kl(state):
    """An old rejected 06 may still have its intact 05 winner and DP history."""
    previous = state["winner"].get("kl_optimization", {})
    if (not state.get("kl_finished") or state.get("joint_finished")
            or state.get("kl_rechecked") or previous.get("final") == "paired-selection-v1"
            or not state.get("kl_adjacent", {}).get("complete")
            or state["tag"] == "actual_kl" or previous.get("selected")
            or previous.get("parent") != state["tag"]):
        return False
    # Never repurpose a slot belonging to a pending save or a later phase.
    return (not any(state.get(k) for k in ("blocks", "plus_progress", "stream_hash",
            "block_schedule", "block_output_checks", "joint_input", "save_offer",
            "archive_pending", "post_state", "publication"))
            and "RCO" not in state.get("archives", {})
            and (state.get("stage_best") or {}).get("stage", "RCO") == "RCO")


def _prepare_joint(job):
    """Bind the output baseline and suspended Lion updates to the exact input."""
    if job is None:
        return False
    state = job.state
    # The slot's SHA-256 has just been verified or sealed in choose(). Include
    # the source and training data: the same GGUF can have different teachers.
    key = copy.deepcopy(dict(
        gguf=state["digest"], source=state["identity"]["signature"],
        tokenizer=state["identity"]["tokenizer"], block=state.get("block_data"),
        calibration=state.get("joint_calibration"), plus=state.get("gsq_plus")))
    previous = state.get("joint_input")
    if state.get("block_recipe"):
        from .quant_block_guard import rules
        if previous is not None and previous != key and state.get("blocks"):
            raise ValueError("GSQ joint input changed after committed blocks. Checkpoint preserved.")
        if state.get("joint_guard") != rules():
            previous_guard = (state.get("joint_guard") or {}).get("version")
            if (previous_guard not in (None, "guarded-output-segments-v1")
                    or state.get("joint_finished")):
                raise ValueError("Unknown or completed GSQ checkpoint. Checkpoint preserved.")
            # The incumbent was just hash-verified in choose(). Never promote
            # the old unchecked prefix or its Lion state into a guarded run.
            if any(state.get(k) for k in ("blocks", "block_output_checks", "plus_progress","joint_retry")):
                from .quant_resume import _json
                stem = "previous-07-v1" if previous_guard else "previous-07"
                old = job.path(stem+".json")
                scratch = job.path(job.other()+".part")
                backup = job.path(stem+".part")
                if backup.exists() and scratch.exists():
                    raise ValueError("Previous GSQ stage backup already exists. Checkpoint preserved.")
                if not old.exists():
                    _json(old, {k:state.get(k) for k in (
                        "digest", "tag", "joint_input", "block_schedule", "blocks",
                        "block_output_checks", "plus_progress", "stream_hash", "joint_guard", "joint_retry")})
                elif json.loads(old.read_bytes()).get("digest") != state["digest"]:
                    raise ValueError("Mismatched GSQ stage backup. Checkpoint preserved.")
                if scratch.is_file():
                    scratch.rename(backup)
                print(f"GSQ · 07 이전 작업 보관 · {old.parent} · {state['tag']} 기준으로 07 재시작",
                      flush=True)
            job.save(joint_guard=rules(), joint_input=key, blocks=[], block_output_checks=[], joint_retry=None,
                     block_schedule=None, plus_progress=None, stream_hash=None)
            return False
    if previous is not None and previous != key:
        if state.get("blocks"):
            # The old parent would be needed to reconstruct the committed
            # prefix. Never truncate an interrupted, unrelated checkpoint.
            raise ValueError("GSQ joint input changed after committed blocks. Checkpoint preserved.")
        print("GSQ · 07 입력 변경 · 전체 출력 기준 재측정 · Lion 초기화", flush=True)
        job.save(joint_input=key, block_output_checks=[], block_schedule=None,
                 plus_progress=None, stream_hash=None)
    elif previous is None:
        # Compatible pre-binding jobs were sealed against state.digest. They
        # keep their original optimizer and all completed layer checkpoints.
        job.save(joint_input=key)
    return bool(state.get("blocks"))


def replacement_check(original, previous, candidate, *, policy="bounded-v1"):
    from .quant_guard import report_gate

    current = report_gate(previous, candidate, bounded=True, policy=policy)
    first = report_gate(original, candidate, bounded=True, policy=policy)
    return dict(previous=current, original=first, passed=current["passed"] and first["passed"])


def portable_improved(previous, candidate):
    """Only retire an approved portable GGUF after paired, full-vocabulary checks."""
    from .quant_block_guard import selection_passes
    try:
        if previous["schema"] != 2 or any(
            previous[key] != candidate[key] for key in summary(previous) if key != "metrics"
        ):
            return False
        vocab = previous["metrics"]["vocabulary"]
        if type(vocab) is not int or vocab<2:
            return False
        for before,after in ((previous,candidate),(previous["selection"],candidate["selection"])):
            if (not before["token_ids_sha256"] or before["input_set"]!=after["input_set"]
                    or not selection_passes(before,after)):
                return False
            for split in (before,after):
                for m in (split["metrics"],split["long_context_8192_plus"]):
                    if m["vocabulary"]!=vocab or m["kl_direction"]!="source || gguf" or m["unit"]!="nats":
                        return False
        return previous["token_ids_sha256"]!=previous["selection"]["token_ids_sha256"]
    except (KeyError,TypeError,ValueError,OverflowError):
        return False


def replacement_allowed(result, key):
    from .quant_guard import POLICIES, needs_initial_report, report_gate

    repair = result["repair"]
    gate = repair["comparison"]
    if (repair.get("save_mode", "replace") != "replace" or repair["previous_id"] != key
            or gate["accepted"] is not True
            or result.get("same_bpw_comparison", {}).get("passed", True) is not True):
        return False
    if result.get("pipeline")=="portable-gsq-v1":
        return (gate["candidate"]==result["quality"] and gate["meets_quality_gate"] is True
                and portable_improved(gate["previous"],gate["candidate"]))
    plan = result.get("plan_selection", {})
    policy = plan.get("acceptance_policy")
    if policy in POLICIES:
        try:
            previous, candidate = gate["previous"], gate["candidate"]
            publication = result["same_bpw_comparison"]
            if (gate.get("policy") != policy or publication.get("separate") is not False
                    or not all(c["passed"] is True for c in publication["checked"])
                    or candidate != report_snapshot(result["quality"])
                    or not comparable(previous, candidate)):
                return False
            if needs_initial_report(plan):
                if not report_gate(plan["initial_report"], candidate, bounded=True, policy=policy)["passed"]:
                    return False
            check = replacement_check(gate["original"], previous, candidate, policy=policy)
            return check["passed"] and gate["decision"] == check
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return False
    return (gate["candidate"] == summary(result["quality"])
            and improved(gate["previous"],gate["candidate"]))


def selection_key(quality, *, balanced=False, guarded=False, policy=None):
    if guarded:
        from .quant_guard import rank as composite_rank
        return composite_rank(quality, policy=policy)
    # The held-out report and replacement gate never drive proposal selection.
    metrics = quality["selection"]["metrics"]
    if not _valid(metrics):
        raise ValueError("Invalid plan selection measurements")
    drift = sum(v["selection_hidden_state_nmse"] for v in quality["layers"])/len(quality["layers"])
    if not math.isfinite(drift):
        raise ValueError("Invalid candidate layer measurements")
    rank = metrics["kl_divergence"], -metrics["top1_matches"], drift
    if balanced:
        p95 = metrics["kl_p95"]
        if not math.isfinite(p95) or p95 < 0:
            raise ValueError("Invalid selection KL percentile")
        return (.95 * rank[0] + .05 * p95, *rank)
    return rank


def _inspection_options(profile, layout):
    """Use the same decoder mask after encoding, repair and final publication."""
    from .quant_depth import depth_grid
    floors = (layout or {}).get("projection_floors")
    return {"decoder_floors": floors} if depth_grid(profile, floors) else {}


def _publish_bytes(candidate, path, profile, result, *, intermediate=False):
    import export31
    # Close-on-delete scratch handles are never renamed into the catalog.
    candidate.seek(0)
    size = os.fstat(candidate.fileno()).st_size
    digest = hashlib.sha256()
    action = "단계별 후보 보존 중" if intermediate else "선택한 파일 저장 중"
    print(f"GGUF · {action} · {size/2**30:.2f} GiB",flush=True)
    from .quant_resume import active as job, progress
    # Copy and verify the file. The worker exit status confirms publication.
    total = 2 * size
    completed = 0
    interval = max(1, total // 100)
    def advance(count):
        nonlocal completed
        previous = completed
        completed += count
        if not intermediate and (completed // interval != previous // interval or completed == total):
            progress(phase="Save", done=completed, total=total)
    verify = ({"existing_plan": result["plan"]} if intermediate or "refinement" in result
              else _inspection_options(profile, result))

    def verify_layout():
        if (path.stat().st_size != size or
                export31.inspect(path, profile, target_bpw=result["target_bpw"], **verify)["plan"] != result["plan"]):
            raise ValueError("GGUF publication mismatch")

    staged = job is not None and path == job.path("publish.part")
    # A failed final inspection may have left an exact copy of the sealed winner.
    # Reuse it only after checking both files against the checkpoint.
    if (staged and job.state.get("digest") and path.is_file() and path.stat().st_size == size):
        with path.open("rb") as saved:
            saved_hash = hashlib.file_digest(saved, "sha256").hexdigest()
        if saved_hash == job.state["digest"]:
            if job.seal(candidate) != saved_hash:
                raise ValueError("GGUF winner checksum mismatch")
            verify_layout()
            result["sha256"] = saved_hash
            advance(total)
            print("GGUF · 저장본과 선택 후보의 SHA-256 일치 · 기존 저장본 사용", flush=True)
            return
        candidate.seek(0)
    mode = "wb" if staged or intermediate else "xb"
    with path.open(mode) as output:
        from .disk_guard import check
        while chunk := candidate.read(16*2**20):
            check()
            digest.update(chunk)
            output.write(chunk)
            advance(len(chunk))
        output.flush()
        os.fsync(output.fileno())
    verify_layout()
    if not intermediate:
        print("GGUF · 저장한 파일 SHA-256 대조 중",flush=True)
    check = hashlib.sha256()
    with path.open("rb") as saved:
        while chunk := saved.read(16*2**20):
            check.update(chunk)
            advance(len(chunk))
    if check.digest() != digest.digest():
        raise ValueError("Saved GGUF checksum mismatch")
    result["sha256"] = digest.hexdigest()


def choose(tmp, profile, name, work, *, prior=None, repair=None, baseline=None, target_bpw=None,
           quality_mode="fast", started=None, reference=None, group_source=None, plus=None):
    import dense31 as d
    import export31
    from quality_data31 import GSQ_STEPS, REFIT_STEPS
    from .quant_report import quality_report
    from .quant_repair import refine
    from .quantization import RCO, current_plan
    from .quant_budget import check_iq2_plan, legacy_m

    from .quant_resume import active as job

    mixed = profile in RCO
    balanced = quality_mode == "balanced"
    from .quant_guard import (VERSION, WEIGHTS, POLICIES, OUTPUT_FIRST, LIMITS, MIN_GAIN, JOINT_GAIN,
                              publish_allowed, promotion, bounded_promotion)
    from .quant_decision import stage_offer, commit_stage
    from .quant_policy import aligned, VERSION as evaluation_policy
    from . import quant_gemma as gemma
    from . import quant_fast as fast
    from . import quant_depth as depth
    guarded = bool(job and job.state.get("quality_policy") == VERSION)
    modern = aligned()
    policy = job.state.get("acceptance_policy") if job else None
    bounded = policy in POLICIES
    output_first = policy == OUTPUT_FIRST
    archiving = bool(output_first and quality_mode != "fast" and getattr(job, "export_context", None))
    if archiving:
        from . import quant_archive as archive
    if bounded and not modern:
        raise ValueError("Bounded acceptance requires the aligned evaluation protocol")

    def consider(record, quality, rank, incumbent, *, seed=False, kl_parent=None):
        strict = modern and (guarded or dual) and not seed
        if kl_parent is not None:
            decision = kl_selection_check(job, kl_parent, quality)
            passed = decision["passed"]
            check = decision["checks"]["incumbent"]
            regressions = check["regressions"]
            strict = True
            record.update(acceptance=decision, promoted=passed)
            reason = "채택" if passed else "05 유지 · " + ", ".join(check["reasons"])
            print(f"RCO · 06 전체 SELECTION · ΔKL {check['delta']['kl']:+.9g} · "
                  f"ΔTop-1 {check['delta']['top1_matches']:+d} · {reason}", flush=True)
        elif bounded:
            if incumbent is None:
                job.state["initial_report"] = report_snapshot(quality)
            initial = records[0]["rank"] if incumbent is not None else None
            decision = bounded_promotion(rank, incumbent, initial, policy=policy)
            record["acceptance"] = decision
            passed = decision["passed"]
            checks = decision["checks"]
            regressions = sorted({k for check in checks.values() for k in check["regressions"]})
            strict = False
            if decision["relaxed"]:
                reason = "KLD·Top-1 우선 채택 · 보조 지표 악화" if output_first else "허용 범위 내 채택"
                print(f"GGUF · {record['tag']} · {reason} · {', '.join(regressions)}", flush=True)
            elif not passed:
                reasons = [f"{label}={','.join(c['reasons'])}" for label,c in checks.items() if not c["passed"]]
                print(f"GGUF · {record['tag']} · 기존 후보 유지 · {' '.join(reasons)}", flush=True)
        else:
            passed, regressions = promotion(rank, incumbent, strict=strict)
        if modern:
            record.update(promoted=passed, regressions=regressions, require_no_regression=strict,
                          report_metrics=quality["metrics"], report_by_group=quality["by_group"],
                          report_mean_hidden_nmse=math.fsum(
                              layer["hidden_state_nmse"] for layer in quality["layers"]) / len(quality["layers"]))
            if "benchmark" in quality:
                record.update(report_input_set=quality["input_set"],
                              report_token_ids_sha256=quality["token_ids_sha256"],
                              report_sequences=quality["sequences"], report_input_tokens=quality["input_tokens"],
                              report_tool_call_body=quality["tool_call_body"],
                              report_long_context_8192_plus=quality["long_context_8192_plus"])
            if regressions and not bounded:
                print(f"GGUF · {record['tag']} · 기존 후보 유지 · 악화 {', '.join(regressions)}", flush=True)
        return passed

    def key_for(quality):
        return selection_key(quality, balanced=balanced, guarded=guarded or dual or bounded, policy=policy)

    plan_file = work/f"plan-{profile}.json"
    if mixed and not current_plan(plan_file, profile, target_bpw=target_bpw):
        raise ValueError("RCO 배정 기준이 바뀌었습니다. 양자화를 다시 시작하세요.")
    plan = json.loads(plan_file.read_bytes()) if mixed else None
    wide = bool(plan and plan.get("iq_formats"))
    dual = bool(plan and plan.get("embedding_policy") == gemma.policy())
    recipe = job.state.get("depth_recipe") if job else None
    use_depth = bool(dual and recipe)
    if use_depth:
        from .quant_groups import partition
        if recipe != depth.recipe(profile, plan["target"]) or not fast.compare_fast():
            raise ValueError("Incompatible IQ depth recipe")
        _, edits = partition([dict(name=k, layer=int(k.split(".")[3]) if k != gemma.HEAD else 60)
                              for k in plan["plan"]], d.cfg, getattr(d,"pair_info",None))
        if job.state.get("depth_edited", edits["edited"]) != edits["edited"]:
            raise ValueError("Changed ARA projections on resume")
        job.state["depth_edited"] = edits["edited"]
        plan = dict(plan, depth_edited=edits["edited"])
    extra_tags = fast.EXTRA + (depth.TAGS if use_depth else ())
    plans = [("balanced" if mixed else "fixed",plan)]
    if mixed and "alternative" in plan:
        plans.append(("development",plan["alternative"]))
    if dual:
        def fast_winner():
            # The next Fast proposal depends on the winner at that point in
            # the original sequence, which can differ from the final winner.
            if job and not search and replayed and replayed < len(records):
                row = next(r for r in reversed(records[:replayed]) if r.get("promoted"))
                return row["embedding_type"], row["drift"], row.get("embedding_imatrix", True)
            incumbent = options[0][2]
            return (incumbent["plan"]["token_embd.weight"],
                    [layer["selection_hidden_state_nmse"] for layer in incumbent["quality"]["layers"]],
                    incumbent.get("embedding_imatrix", True))

        if fast.compare_fast() and quality_mode == "fast":
            import allocate31
            table = json.loads(((work if repair else d.work)/"sensitivity.json").read_bytes())
            plans = fast.plans(plan, fast_winner, table, allocate31.solve, q4_first=output_first)
        else:
            plans = fast.head_plans(plan, lambda: fast_winner()[0], q4_first=output_first)
        if reference is None:
            # Reuse the source answer positions only. Both students still run end-to-end.
            reference = {}
    if mixed or repair:
        capture = json.loads((d.work/"capture.json").read_bytes())
        calibration = dict(capture,cache_id=d.work.name,gsq_steps=GSQ_STEPS,
                           repair_steps=REFIT_STEPS if repair else None,
                           rco_steps=plan["rco_steps"] if mixed else None)
        if dual:
            calibration["fast_rco_steps_per_head"] = plan["rco_steps"]
            calibration["rco_steps"] *= len(gemma.HEADS)
    size = plan["bytes"] if mixed else prior["size"]
    extra = (job.free_slots() if job else 0)
    slots = 2
    if archiving:
        remaining = set(archive.STAGES) - job.state.get("archives", {}).keys()
        if job.state.get("archive_pending"):
            pending = job.state["archive_pending"]
            from .quantization import destination
            if destination(pending["name"], profile).is_file():
                remaining.discard(pending["stage"])
        slots += len(remaining)
        print(f"GGUF · 단계별 별도 보존 · Fast / RCO / BlockJoint · "
              f"추가 저장 예상 {len(remaining)*size/2**30:.2f} GiB", flush=True)
    streams = 0
    if job and (job.state.get("joint_calibration") or job.state.get("block_data")) and not job.state.get("joint_finished"):
        from .quant_block import VALID
        data = job.state.get("joint_calibration", {})
        from .quant_calibration import LARGE
        # Bounded cohorts replay training activations from the accepted prefix.
        # Only validation must survive across blocks in those jobs.
        positions = job.state.get("block_data", {}).get("validation_tokens") or VALID * data["tokens_per_window"]
        if data and data.get("recipe") != LARGE:
            positions += data["tokens"]
        hidden = int(d.hdr[d.pre+"embed_tokens.weight"]["shape"][1])
        streams = 2 * 2 * 2 * positions * hidden
        extra += sum(path.stat().st_size for slot in ("stream0.bin", "stream1.bin")
                     if (path := job.path(slot)).exists())
        if job.state.get("block_recipe"):
            # Keep validated scale patches separately. Even all Q8_0 needs
            # at most two scale bytes per 32 elements. Exclude the tied head.
            from .quant_block import NAMES
            elements = sum(math.prod(v["shape"]) for k,v in d.hdr.items()
                           if ".layers." in k and k.endswith(tuple(NAMES.values())))
            streams += 2*((elements+31)//32)
            from .quant_block_guard import rules
            if (job.state.get("joint_guard") != rules() and
                    any(job.state.get(k) for k in ("blocks","block_output_checks","plus_progress","joint_retry"))):
                old = job.path(job.other()+".part")
                if old.is_file():
                    extra -= old.stat().st_size
    post = job.state.get("post_recipe") if job else None
    scale_stage = bool(job and (post or (quality_mode == "high" and job.state.get("scale_kl_recipe")))
                       and not job.state.get("scale_kl_finished"))
    teacher_bytes = 0
    if scale_stage and post:
        from .quant_refine_data import EXTENT, UNIT, STRIDE
        vocab = int(d.hdr[d.pre+"embed_tokens.weight"]["shape"][0])
        teacher_bytes = EXTENT * (UNIT // STRIDE) * vocab * 2
        # Sealed parent, two refinement slots and the current IQ proposal.
        slots += 2
        elements = sum(math.prod(v["shape"]) for k, v in d.hdr.items()
                       if ".layers." in k and len(v["shape"]) == 2)
        streams = max(streams, 6*4*((elements+31)//32))
        extra += sum(path.stat().st_size for slot in ("scale-teacher.bin", "scale0.bin", "scale1.bin",
                     "refine-grad0.bin", "refine-grad1.bin", "codes.part")
                     if (path := job.path(slot)).exists())
        print(f"GGUF · post-joint {post['mode']} · {post['steps']} steps · "
              f"rolling BF16 reference {teacher_bytes/2**30:.2f} GiB", flush=True)
    elif scale_stage:
        from .quant_teacher import required_bytes
        teacher_bytes = required_bytes(job, int(d.hdr[d.pre+"embed_tokens.weight"]["shape"][0]))
        # The two optimizer slots replace the residual streams after the joint
        # winner is sealed. Bound even a full set of 32-weight blocks.
        elements = sum(math.prod(v["shape"]) for k, v in d.hdr.items()
                       if ".layers." in k and len(v["shape"]) == 2)
        streams = max(streams, 2*2*4*((elements+31)//32))
        extra += sum(path.stat().st_size for slot in ("scale-teacher.bin", "scale0.bin", "scale1.bin")
                     if (path := job.path(slot)).exists())
        from .quant_calibration import LARGE
        info = job.state.get("kl_calibration", {})
        if info.get("recipe") == LARGE and "full_joint_teacher" not in job.state:
            # Pin the storage decision before RCO. Resuming must never reinterpret
            # a single rolling extent as a complete set of teacher distributions.
            full = info["tokens"] // 16 * int(d.hdr[d.pre+"embed_tokens.weight"]["shape"][0]) * 2
            enough = shutil.disk_usage(job.folder).free + extra >= slots*size + streams + full + 2*2**30
            job.save(full_joint_teacher=enough)
            if enough:
                teacher_bytes = full
            print(f"GGUF · BF16 teacher · {'full cache' if enough else 'rebuild per chunk'}", flush=True)
        print(f"GGUF · scale KL · {teacher_bytes/2**30:.2f} GiB temporary teacher cache", flush=True)
    needed = slots*size + streams + teacher_bytes + (2*2**30 if job else 256*2**20)
    if job:
        from .quant_storage import reserve
        reserve(job, name, profile, needed-extra)
        if job.state.get("output_dir"):
            tmp = job.path("publish.part")
            if repair:
                repair["save_mode"] = "separate"
    elif shutil.disk_usage(work).free + extra < needed:
        raise OSError(f"GGUF 후보와 체크포인트 저장에 {(needed-extra)/2**30:.2f} GiB의 여유 공간이 필요합니다.")

    search = None
    if quality_mode != "fast":
        import allocate31
        from .quant_search import Search

        # Manual BPW plans share the original measurement table. Repairs have
        # their own updated table. Never reuse a historical allocation by name.
        source = work if repair else d.work
        rows = json.loads((source / "sensitivity.json").read_bytes())
        fast_rows = rows
        policies = None
        if guarded:
            from .quant_measure import second_pass
            rows, policies, calibration["second_pass"] = second_pass(source, rows, quality_mode, job)
        # Old resume records predate the per-job time target.
        seconds = job.state.get("search_seconds", (3 if balanced else 8)*3600) if job else None
        search = Search(quality_mode, started if started is not None else time.monotonic(),
                        rows, plan, allocate31.solve, seconds=seconds)
        search.policies = policies
        search.bounded = bounded
        search.acceptance_policy = policy
        if archiving:
            search.archive_fast = lambda: archive.publish(job, "Fast")
        search.fast_rows = fast_rows
        if job and job.state.get("rco_sampling"):
            from .quant_sampling import checkpoint_limit
            search.draw_limit = checkpoint_limit(job.state)
            preset = job.state["args"][1]
            print(f"RCO · {preset} · adaptive Gumbel 2–{search.draw_limit}",flush=True)
        if group_source is not None:
            from .quant_groups import partition, verify_payload

            search.groups, context = partition(rows, *group_source)
            if job:
                if job.state.get("group_context", context) != context:
                    raise ValueError("ARA group membership differs from the saved search")
                if "group_context" not in job.state:
                    job.save(group_context=context)
            print(f"RCO · {context['source']} · {context['counts']}", flush=True)
        plans = search.propose()
        calibration["sensitivity_gsq_steps"] = calibration.pop("gsq_steps")
        calibration["cached_plan_steps"] = calibration.pop("rco_steps")
        if reference is None:
            reference = {}
    options = []
    records = []
    shared = None
    with ExitStack() as stack:
        if job:
            state = job.state
            records = copy.deepcopy(state.get("records", []))
            if search:
                search.solutions = state.get("solutions", [])
                search.replay = len(records) + int("encoding" in state)
                search.first_stage = records[0]["tag"] if records else state.get("encoding", [None,None])[1]
            if state["slot"]:
                winner = job.open(stack, state["slot"], keep=True)
                if job.seal(winner) != state["digest"]:
                    raise ValueError("저장된 GGUF 후보의 체크섬이 일치하지 않습니다.")
                result = copy.deepcopy(state["winner"])
                options.append((key_for(result["quality"]), winner, result, state["tag"]))
                if guarded:
                    search.floors = state.get("projection_floors", {})
                if repair:
                    shared = {v["name"]:v for v in result["repair"]["remeasured"]}
            if not search and state.get("fast_finished"):
                plans = ()
            if search and state.get("search_finished"):
                plans = ()
                search.fast_extras = sum(r["tag"] in extra_tags for r in records)
                search.runs = state["runs"]
                search.done = state["stop"]
                if balanced or guarded:
                    search.winning_layout = state["balanced_plan"] if balanced else state["winning_layout"]
                    search.prepare_layout(search.winning_layout)
                    search.winning_schedule = search.schedule
        replayed = 0
        for tag, layout in plans:
            begin = time.monotonic()
            control = bool(search and search.raw and not guarded and not dual)
            if balanced or guarded:
                search.prepare_layout(layout["plan"])
            if guarded:
                floor_key = "control_floors" if use_depth and search.raw else "projection_floors"
                if floor_key in state and state[floor_key] != search.floors:
                    raise ValueError("Projection protection settings changed")
                state[floor_key] = search.floors
                if options and options[0][3].startswith("fast_") and not search.raw:
                    search.reencode = set(search.schedule)
            if job and replayed < len(records):
                from .quant_search import fingerprint
                row = records[replayed]
                if row["tag"] != tag or row["plan_sha256"] != (fingerprint(layout) if layout else None):
                    raise ValueError("Stored candidate sequence differs from current allocator")
                if not search:
                    replayed += 1
                    continue
                cached = dict(layers=[dict(selection_hidden_state_nmse=x) for x in row["drift"]])
                accepted = search.observe(layout, tuple(row["rank"]), cached, row["seconds"], row["eval_seconds"])
                if modern and accepted != row["promoted"]:
                    raise ValueError("Candidate promotion differs from the checkpoint.")
                replayed += 1
                search.replay -= 1
                continue
            if job and search:
                search.replay = 0
            limit = search.config["proposals"] if search else (
                len(gemma.HEADS) + int(gemma.adaptive()) if dual else len(plans))
            if dual and fast.compare_fast():
                limit += len(extra_tags)
            index = len(search.history) + 1 if search else len(records) + 1
            step = "control" if control else f"{index}/{limit}"
            print(f"GGUF · {quality_mode} · {tag} · {step}",flush=True)
            # Windows reserves the scratch path and removes it on last handle close.
            # GGUFReader / NumPy use the open file itself, never a second open by path.
            if job:
                from .quant_search import fingerprint
                slot = job.other()
                token = [slot, tag, len(records), fingerprint(layout) if layout else None]
                keep = state.get("encoding") == token and job.path(slot+".part").is_file()
                job.save("encode · "+tag, encoding=token, solutions=search.solutions if search else [])
                handle = job.open(stack, slot, keep=keep)
                if search:
                    search.resume_encoder = True
            else:
                handle = stack.enter_context(tempfile.NamedTemporaryFile(
                    mode="w+b",dir=work,prefix="candidate-",suffix=".gguf",delete=True))
            result = export31.write_candidate(handle,profile,name,plan=layout,target_bpw=target_bpw,
                                               reuse=options[0][1] if options else None, tuning=search)
            if job and repair and not control:
                # Replaying a partially repaired payload would apply the repair twice.
                job.path("encoder.json").write_bytes(b"")
            if search and layout["bytes"] != plan["bytes"]:
                raise ValueError("Search changed the requested GGUF payload budget")
            if repair and not control:
                details = copy.deepcopy(repair)
                if dual and gemma.adaptive():
                    details["compare_embedding"] = True
                refine(handle, profile, details, shared=shared,
                       reencoded=search.reencode if balanced or guarded else ())
                handle.flush()
                os.fsync(handle.fileno())
                result = export31.inspect(handle, profile, target_bpw=target_bpw,
                                          **_inspection_options(profile, layout))
                details["changed_formats"] = {
                    k:[prior["plan"][k],v] for k,v in result["plan"].items() if prior["plan"][k]!=v}
                result["repair"] = details
            if search:
                previous = options[0][2]["iq_refinement"] if options else {}
                result["iq_refinement"] = {
                    key: row for key, row in {**previous, **search.audit}.items()
                    if result["plan"].get(key) in ("IQ2_S","IQ3_S") and "tile_steps" in row}
            if legacy_m(profile):
                floors = check_iq2_plan(result["plan"], gguf=True, wide=wide)
                result["precision_floor"] = dict(layers=list(range(52,60)), minimum_formats=floors,
                                                 allocator_signature=plan["allocator_signature"])
            eval_started = time.monotonic()
            quality = quality_report(handle,label=tag,reference=reference)
            result["quality"] = quality
            if search and search.groups:
                budgets = layout["group_budgets"]
                measured = verify_payload(quality, budgets, search.groups)
                result["rco_groups"] = dict(context, budgets=budgets, measured_bytes=measured,
                                            assigned_by="sensitivity DP with selection feedback",
                                            joint_loss="none" if balanced else "full-vocabulary KL")
            rank = key_for(quality)
            selection = quality["selection"]
            if records and selection["token_ids_sha256"] != records[0]["token_ids_sha256"]:
                raise ValueError("Candidate selection inputs changed")
            records.append(dict(selection,tag=tag,mean_hidden_nmse=rank[-1],
                                actual_bpw=result["actual_bpw"],types=result["types"]))
            elapsed = time.monotonic()-begin
            records[-1].update(seconds=round(elapsed,3), eligible=not control)
            if use_depth and "depth_stats" in layout:
                records[-1].update(depth_bpw=layout["depth_stats"],
                                   depth_floors=layout["projection_floors"])
            if dual:
                records[-1]["embedding_type"] = layout["embedding_type"]
                if gemma.adaptive() and (not search or search.raw):
                    records[-1]["embedding_imatrix"] = layout.get("embedding_imatrix", True)
                    result["embedding_imatrix"] = records[-1]["embedding_imatrix"]
                    if fast.compare_fast():
                        previous = options[0][2] if options else {}
                        carried = {k:v for k,v in previous.get("fast_encoder", {}).items()
                                   if previous["plan"].get(k) == result["plan"].get(k)}
                        result["fast_encoder"] = {**carried, **result.get("fast_encoder", {})}
                        records[-1]["native_rows"] = sum(r["native_rows"] for r in result["fast_encoder"].values())
                        records[-1]["custom_rows"] = sum(r["custom_rows"] for r in result["fast_encoder"].values())
                        print(f"GGUF · {tag} · GGML {records[-1]['native_rows']:,} / "
                              f"GSQ {records[-1]['custom_rows']:,} rows", flush=True)
            if balanced or guarded or dual or bounded:
                records[-1]["selection_score"] = rank[0]
            promoted = not control and consider(
                records[-1], quality, rank, options[0][0] if options else None,
                seed=(not search or search.raw) and records[-1].get("embedding_imatrix", True)
                     and tag not in extra_tags)
            if search:
                from .quant_search import fingerprint
                records[-1].update(plan_sha256=fingerprint(layout), proxy=layout["objective"],
                                   allocation_origin=layout.get("origin", "development_dp"),
                                   report_metrics=quality["metrics"])
                if search.groups:
                    records[-1]["group_budgets"] = layout["group_budgets"]
                if control:
                    records[-1]["purpose"] = "unrefined IQ control"
                accepted = search.observe(layout, rank, quality, elapsed, time.monotonic()-eval_started)
                if modern and accepted != promoted:
                    raise ValueError("Search and export selected different candidates.")
            # A local phase winner can lose to the overall Fast winner.
            sealed = job.seal(handle) if job and promoted else None
            if archiving and search and not search.raw:
                archive.track(job, "RCO", tag, handle, result, rank, digest=sealed)
            if not promoted:
                handle.close()
            else:
                if options:
                    options.pop()[1].close()
                options.append((rank,handle,result,tag))
                if repair:
                    shared = {row["name"]:row for row in details["remeasured"]}
            if job:
                if not search:
                    records[-1].update(plan_sha256=token[-1], promoted=promoted)
                records[-1].update(drift=[row["selection_hidden_state_nmse"] for row in quality["layers"]],
                                   rank=list(rank), eval_seconds=time.monotonic()-eval_started)
                replayed = len(records)
                if options and options[0][1] is handle:
                    state.update(slot=slot, tag=tag, winner=copy.deepcopy(result), digest=sealed)
                state.pop("encoding", None)
                job.save("selection", records=copy.deepcopy(records), solutions=search.solutions if search else [])
            if balanced or guarded or dual or bounded:
                print(f"GGUF · {tag} · selection P95 {selection['metrics']['kl_p95']:.6f} · score {rank[0]:.6f}", flush=True)
            print(f"GGUF · {tag} · selection KL {selection['metrics']['kl_divergence']:.6f} · "
                  f"top-1 {selection['metrics']['top1_agreement_pct']:.2f}%",flush=True)

        if job and not search and not state.get("fast_finished"):
            job.save("Fast · GGUF", fast_finished=True)
        if job and search and not state.get("search_finished"):
            if balanced:
                state["balanced_plan"] = search.winning_layout
            elif guarded:
                state["winning_layout"] = search.winning_layout
            job.save("joint" if balanced else "KL", search_finished=True, runs=search.runs, stop=search.done)
        incumbent, winner, result, tag = options[0]
        if search and not (job and state.get("joint_finished")):
            from .quant_block import refine_blocks

            strict_kl = recheck = False
            if quality_mode == "high" and job and state.get("benchmark_recipe"):
                from .quant_kl_trials import enabled
                strict_kl = enabled(job)
                recheck = strict_kl and _recheck_kl(state)
            if quality_mode == "high" and (recheck or not (job and state.get("kl_finished"))):
                from .quant_kl import refine as refine_kl
                begin = time.monotonic()
                if recheck:
                    print("RCO · 06 · 기존 05 후보 및 저장된 KL 최적화 기록으로 재검증", flush=True)
                layout, overrides, step_report = refine_kl(winner, search, result, job)
                step_report.update(parent=tag, selected=False)
                if recheck:
                    step_report["previous"] = result["kl_optimization"]
                offer = None
                if layout:
                    slot = job.other() if job else None
                    handle = (job.open(stack, slot) if job else
                              stack.enter_context(tempfile.NamedTemporaryFile(mode="w+b", dir=work)))
                    search.resume_encoder = False
                    # Only the measured KL overrides may differ from the incumbent.
                    search.reencode = set()
                    search.overrides = overrides
                    candidate = export31.write_candidate(handle, profile, name, plan=layout,
                                                          target_bpw=target_bpw, reuse=winner, tuning=search)
                    if step_report.get("final") == "paired-selection-v1":
                        from .quant_kl_trials import verify_export
                        step_report["verified_payload"] = verify_export(winner, handle, overrides)
                    quality = quality_report(handle, label="actual_kl", reference=reference)
                    kl_parent = None
                    if strict_kl:
                        from .quant_bench import matched_parent
                        kl_parent = matched_parent(winner, job, result["quality"], quality)
                        step_report["full_parent"] = dict(
                            remeasured=kl_parent is not result["quality"],
                            small_tiles=kl_parent["benchmark"]["small_tiles"],
                            selection=kl_parent["selection"]["metrics"])
                    if search.groups:
                        verify_payload(quality, result["rco_groups"]["budgets"], search.groups)
                    rank = key_for(quality)
                    selection = quality["selection"]
                    if selection["token_ids_sha256"] != records[0]["token_ids_sha256"]:
                        raise ValueError("KL selection inputs changed")
                    records.append(dict(selection, tag="actual_kl", mean_hidden_nmse=rank[-1],
                                        actual_bpw=candidate["actual_bpw"], types=candidate["types"],
                                        eligible=True, seconds=round(time.monotonic()-begin, 3),
                                        report_metrics=quality["metrics"], parent=tag))
                    if guarded:
                        records[-1]["selection_score"] = rank[0]
                    passed = consider(records[-1], quality, rank, incumbent, kl_parent=kl_parent)
                    if strict_kl:
                        step_report["full_selection"] = records[-1]["acceptance"]
                    sealed = job.seal(handle) if job and (passed or strict_kl) else None
                    if "verified_payload" in step_report:
                        step_report["verified_payload"].update(
                            gguf_sha256=sealed, parent_gguf_sha256=state["digest"])
                    # The RCO archive can have its own leader. Never use a
                    # secondary tie-breaker to retire the same 05 incumbent.
                    same_leader = archiving and (state.get("stage_best") or {}).get("slot") == state["slot"]
                    retained = archiving and not (strict_kl and not passed and same_leader) and archive.track(
                        job, "RCO", "actual_kl", handle,
                        {**result, **candidate, "quality":quality}, rank, digest=sealed)
                    if passed:
                        winner.close()
                        incumbent, winner, tag = rank, handle, "actual_kl"
                        result.update(candidate, quality=quality)
                        for key in overrides:
                            result["iq_refinement"].pop(key, None)
                        if repair:
                            result["repair"]["changed_formats"] = {
                                k:[prior["plan"][k],v] for k,v in result["plan"].items() if prior["plan"][k]!=v}
                        if legacy_m(profile):
                            check_iq2_plan(result["plan"], gguf=True, wide=wide)
                        step_report["selected"] = True
                        if job:
                            state.update(slot=slot, tag=tag, digest=sealed)
                    else:
                        offer = None if retained else stage_offer(job, "actual_kl", handle,
                                            dict(result, kl_optimization=step_report), quality,
                                            records, candidate=candidate)
                        handle.close()
                    search.overrides = {}
                del overrides
                result["kl_optimization"] = step_report
                if job:
                    commit_stage(job, "joint", offer, kl_finished=True,
                                 kl_rechecked=recheck,
                                 records=copy.deepcopy(records), winner=copy.deepcopy(result))

            if archiving:
                archive.publish(job, "RCO")
            # The KL winner is sealed and self-contained. The next phase
            # needs room for two residual checkpoints, not the option bank.
            if job and state.get("kl_finished") and state.get("adjacent_cache"):
                path = job.path("options.bin")
                if path.is_file() and path.stat().st_size:
                    with path.open("r+b") as bank:
                        bank.truncate(0)

            # Only the scratch copy is writable. It occupies the same second
            # candidate slot as during the allocation search.
            print(f"GSQ · {tag} · joint Attention + MLP · Gumbel codes + scales · Lion", flush=True)
            begin = time.monotonic()
            continuing = _prepare_joint(job)
            scratch = (job.open(stack, job.other(), keep=continuing) if job else
                       stack.enter_context(tempfile.NamedTemporaryFile(
                           mode="w+b", dir=work, prefix="block-", suffix=".gguf", delete=True)))
            if not continuing:
                winner.seek(0)
                shutil.copyfileobj(winner, scratch, length=16*2**20)
                scratch.flush()
                os.fsync(scratch.fileno())
            selected = None
            if balanced:
                from .quant_search import sensitive_blocks
                selected = sensitive_blocks(search.rows, search.winning_layout, result["quality"]["layers"],
                                            search.config["blocks"])
                print(f"GSQ · Balance · joint layers (0-based) {selected}", flush=True)
            report = refine_blocks(scratch, parent=winner, job=job, plus=plus, selected=selected)
            scratch.flush()
            os.fsync(scratch.fileno())
            report.update(parent=tag, selected=False)
            result["block_refinement"] = report
            offer = None
            if any(layer["accepted"] for layer in report["layers"]):
                quality = quality_report(scratch, label="block_joint", reference=reference)
                if search.groups:
                    verify_payload(quality, result["rco_groups"]["budgets"], search.groups)
                rank = key_for(quality)
                selection = quality["selection"]
                if selection["token_ids_sha256"] != records[0]["token_ids_sha256"]:
                    raise ValueError("Block selection inputs changed")
                records.append(dict(selection, tag="block_joint", mean_hidden_nmse=rank[-1],
                                    actual_bpw=result["actual_bpw"], types=result["types"],
                                    eligible=True, seconds=round(time.monotonic()-begin, 3),
                                    report_metrics=quality["metrics"], parent=tag))
                if bounded:
                    records[-1]["full_blocks"] = sum(
                        layer.get("block_comparison", {}).get("selected") == "full"
                        for layer in report["layers"])
                if balanced or guarded:
                    records[-1]["selection_score"] = rank[0]
                passed = consider(records[-1], quality, rank, incumbent)
                if report.get("guard") and job and job.state.get("benchmark_recipe"):
                    from .quant_block_guard import selection_passes
                    strict = selection_passes(result["quality"]["selection"], selection)
                    report["full_selection_passed"] = strict
                    if not strict:
                        passed = False
                        records[-1].update(promoted=False, joint_gate="overall_or_long_context")
                        decision = records[-1].get("acceptance")
                        if decision is not None:
                            decision.update(passed=False, relaxed=False, joint_gate="overall_or_long_context")
                        print("GSQ · 07 전체 선정용 KL·Top-1 또는 8K+ 기준 미충족 · 기존 후보 유지", flush=True)
                if archiving:
                    archive.track(job, "BlockJoint", "block_joint", scratch, dict(result, quality=quality), rank)
                if passed:
                    winner.close()
                    winner, tag = scratch, "block_joint"
                    result["quality"] = quality
                    report["selected"] = True
                elif not archiving:
                    offer = stage_offer(job, "block_joint", scratch, result, quality, records)
            if not report["selected"]:
                scratch.close()
            print(f"GSQ · joint selection · {tag}", flush=True)
            if job:
                if report["selected"]:
                    if archiving:
                        best = state["stage_best"]
                        state.update(slot=best["slot"], tag=tag, digest=best["digest"])
                    else:
                        state.update(slot=job.other(), tag=tag, digest=job.seal(winner))
                commit_stage(job, "scale KL" if scale_stage else "publish", offer,
                             joint_finished=True, records=copy.deepcopy(records),
                             winner=copy.deepcopy(result))
        if archiving:
            archive.publish(job, "BlockJoint")
            result["stage_archives"] = copy.deepcopy(state["archives"])
        if scale_stage and post:
            from .quant_post import run as post_refine
            for stream in ("stream0.bin", "stream1.bin"):
                path = job.path(stream)
                if path.is_file():
                    with path.open("r+b") as f:
                        f.truncate(0)
            begin = time.monotonic()
            slot, candidate = post_refine(job, result)
            scratch = job.open(stack, slot, keep=True)
            report = candidate["refinement"]
            quality = candidate["quality"]
            selection = quality["selection"]
            if (selection["token_ids_sha256"] != records[0]["token_ids_sha256"]
                    or candidate["plan"] != result["plan"]):
                raise ValueError("Post-joint inputs or tensor formats changed")
            if search.groups:
                verify_payload(quality, result["rco_groups"]["budgets"], search.groups)
            rank = key_for(quality)
            row = dict(selection, tag="scale_kl", mean_hidden_nmse=rank[-1],
                       actual_bpw=result["actual_bpw"], types=result["types"], parent=tag,
                       eligible=True, seconds=round(time.monotonic()-begin,3),
                       report_metrics=quality["metrics"], selection_score=rank[0],
                       refinement_mode=post["mode"], refinement_tag=report["selected"])
            records.append(row)
            passed = consider(row, quality, rank, key_for(result["quality"]))
            row["refinement_passed"] = report["passed"]
            if not report["passed"]:
                passed = False
                row.update(promoted=False, reason="refinement validation gate")
            result["scale_refinement"] = dict(mode=post["mode"], parent=tag,
                steps=report["steps"], selected=passed, refinement=report)
            offer = None
            if passed:
                winner.close()
                winner, tag = scratch, "scale_kl"
                result["quality"] = quality
                state.update(slot=slot, tag=tag, digest=candidate["sha256"])
            else:
                state["post_offer_slot"] = slot
                offer = stage_offer(job, "scale_kl", scratch, result, quality, records)
                scratch.close()
            print(f"GGUF · post-joint {post['mode']} · selected {tag}", flush=True)
            commit_stage(job, "publish", offer, scale_kl_finished=True, post_state=None,
                         records=copy.deepcopy(records), winner=copy.deepcopy(result))
        elif scale_stage:
            from .quant_scale import refine_scales
            # Never change the sealed post-joint winner. Only the other
            # candidate slot is used, including on interrupted materialization.
            for stream in ("stream0.bin", "stream1.bin"):
                path = job.path(stream)
                if path.is_file():
                    with path.open("r+b") as f:
                        f.truncate(0)
            slot = job.other()
            scratch = job.open(stack, slot)
            begin = time.monotonic()
            report = refine_scales(winner, scratch, job)
            quality = quality_report(scratch, label="scale_kl", reference=reference)
            if search.groups:
                verify_payload(quality, result["rco_groups"]["budgets"], search.groups)
            selection = quality["selection"]
            if selection["token_ids_sha256"] != records[0]["token_ids_sha256"]:
                raise ValueError("Scale KL selection inputs changed")
            rank = key_for(quality)
            # If joint GSQ won, the old RCO rank is no longer the incumbent.
            incumbent = key_for(result["quality"])
            row = dict(selection, tag="scale_kl", mean_hidden_nmse=rank[-1],
                       actual_bpw=result["actual_bpw"], types=result["types"],
                       eligible=True, seconds=round(time.monotonic()-begin, 3),
                       report_metrics=quality["metrics"], parent=tag, selection_score=rank[0])
            records.append(row)
            passed = consider(row, quality, rank, incumbent)
            if not bounded and selection["metrics"]["kl_divergence"] >= result["quality"]["selection"]["metrics"]["kl_divergence"]:
                passed = False
                row.update(promoted=False, reason="no selection KL improvement")
            report.update(parent=tag, selected=passed)
            result["scale_refinement"] = report
            offer = None
            if passed:
                winner.close()
                winner, tag = scratch, "scale_kl"
                result["quality"] = quality
                state.update(slot=slot, tag=tag, digest=job.seal(winner))
            else:
                offer = stage_offer(job, "scale_kl", scratch, result, quality, records)
                scratch.close()
            print(f"GGUF · scale KL · selected {tag}", flush=True)
            commit_stage(job, "publish", offer, scale_kl_finished=True,
                         records=copy.deepcopy(records), winner=copy.deepcopy(result))
        if search and search.groups:
            info = result["rco_groups"]
            info["measured_bytes"] = verify_payload(result["quality"], info["budgets"], search.groups)
            info["joint_kl_steps"] = 0 if balanced else result["kl_optimization"].get("steps", 0)
        if job:
            # The winning slot is sealed. Free the other slot before publication.
            spare = job.path(job.other()+".part")
            if spare.is_file():
                with spare.open("r+b") as f:
                    f.truncate(0)
        result["plan_selection"] = dict(selected=tag,candidates=records,target_bpw=result["target_bpw"],
                                         order=["kl_asc","top1_desc","mean_hidden_nmse_asc"])
        if modern:
            result["plan_selection"]["evaluation_policy"] = result["quality"].get(
                "benchmark", {}).get("version", evaluation_policy)
        if bounded:
            result["plan_selection"].update(acceptance_policy=policy, limits=LIMITS,
                                            min_nmse_gain=MIN_GAIN, joint_nmse_gain=JOINT_GAIN,
                                            initial_report=state.get("initial_report"))
        if balanced:
            result["plan_selection"]["order"].insert(0, "selection_score_asc")
            result["plan_selection"]["score_weights"] = dict(kl_divergence=.95, kl_p95=.05)
        if search:
            result["plan_selection"]["search"] = search.summary()
            calibration["rco_steps"] = sum(x.get("steps",0) for x in search.runs)
            if dual:
                calibration["rco_steps"] += calibration["cached_plan_steps"]
            print(f"GGUF · {quality_mode} · {search.done} · {len(records)} measurements",flush=True)
        if wide:
            result["iq_formats"] = plan["iq_formats"]
            result["projection_floors"] = plan["projection_floors"]
        if dual:
            result["embedding_policy"] = gemma.policy()
            result["embedding_type"] = result["plan"]["token_embd.weight"]
            # Every refinement keeps the winning tied matrix format.
            if gemma.adaptive():
                best_fast = next(r for r in reversed(records) if "embedding_imatrix" in r and r["promoted"])
                if best_fast["embedding_type"] != result["embedding_type"]:
                    raise ValueError("Refinement changed the winning Fast embedding.")
                result["embedding_imatrix"] = best_fast["embedding_imatrix"]
                result["plan_selection"]["fast_winner"] = best_fast["tag"]
                if use_depth:
                    result["plan_selection"]["depth_recipe"] = recipe
                    result["plan_selection"]["depth_scale"] = plan["target"] / depth.IQ2_TARGET
                    if "depth_floors" in best_fast:
                        from .quant_budget import WIDE_ORDER
                        result["iq_formats"] = list(WIDE_ORDER)
                        result["projection_floors"] = best_fast["depth_floors"]
            else:
                result["plan_selection"]["fast_winner"] = next(
                    r["tag"] for r in records[:2] if r["embedding_type"] == result["embedding_type"])
        if guarded:
            result["projection_floors"] = search.floors
        if guarded or dual or bounded:
            result["plan_selection"].update(order=["score_asc","kl_asc","p95_asc","top1_desc","mean_hidden_nmse_asc"],
                                           score_weights=WEIGHTS, transform="x/(1+x) except disagreement")
            if search:
                result["plan_selection"]["search"]["feedback"] = "composite selection score and layer drift"
        if output_first:
            selection = result["plan_selection"]
            for k in ("limits", "min_nmse_gain", "joint_nmse_gain", "score_weights", "transform"):
                selection.pop(k, None)
            selection.update(order=["kl_and_top1_nonregression","p95_asc","mean_hidden_nmse_asc"],
                             embedding_order=["Q4_K","Q3_K"] if dual else None,
                             feedback_score="0.5 * KL/(1+KL) + 0.5 * (1 - Top1)")
            if search:
                selection["search"]["feedback"] = "selection KL and top-1, with layer drift for proposal allocation"
        if mixed or repair:
            result["calibration"] = calibration
        if mixed:
            print(f"RCO · selected {tag} · {result['actual_bpw']:.6f} bpw",flush=True)
        def remeasure(item, path):
            if baseline is not None and prior and prior["id"] == item["id"]:
                return baseline
            print(f"GGUF · 기존 결과를 새 평가 기준으로 재측정 · {path.name}", flush=True)
            return quality_report(path, label="previous", reference=reference)

        # High+ shares the high optimizer. Preserve its actual publication mode.
        mode_name = "high_plus" if plus is not None else quality_mode
        result["quality_mode"] = mode_name
        if repair:
            if prior.get("quality_mode") != mode_name:
                repair["save_mode"] = "separate"
            result["repair"]["save_mode"] = repair["save_mode"]
        # A new filename is already collision-checked. Quality gates control
        # retirement of an existing GGUF, not the creation of a new export.
        if guarded or bounded:
            publish_allowed(result, job, work, separate=not repair or repair["save_mode"] == "separate",
                            remeasure=remeasure if modern else None)
        if repair:
            snapshot = report_snapshot if bounded else summary
            before, after = snapshot(baseline), snapshot(result["quality"])
            mode = repair["save_mode"]
            if mode not in ("replace", "separate") or not comparable(before, after):
                raise ValueError("기존 파일과 새 후보의 평가 기준 또는 측정값이 유효하지 않습니다.")
            if bounded:
                # Carry the first approved GGUF through successive replacements.
                # A separately saved file starts its own chain when it is picked.
                last = prior.get("repair", {}).get("comparison", {})
                original = (last["original"] if last.get("policy") in POLICIES
                            and last.get("accepted") is True else before)
                if original.get("input_set") != before["input_set"]:
                    # The original GGUF may already have been retired. Never compare
                    # its old answer-only aggregate against a full-prompt score.
                    original = before
                    result["repair"]["comparison_baseline"] = "remeasured_previous"
                comparison = replacement_check(original, before, after, policy=policy)
            meets_gate = ((comparison["passed"] if bounded else improved(before, after))
                          and result.get("same_bpw_comparison", {}).get("passed", True))
            gate = dict(previous=before, candidate=after, meets_quality_gate=meets_gate,
                        accepted=mode == "replace" and meets_gate)
            if bounded:
                gate.update(policy=policy, original=original, decision=comparison)
            result["repair"]["comparison"] = gate
            d.savejson(work/"comparison.json",dict(previous_id=prior["id"],save_mode=mode,
                                                   previous_bpw=prior.get("actual_bpw"),
                                                   target_bpw=result["target_bpw"],
                                                   actual_bpw=result["actual_bpw"],comparison=gate,
                                                   plan_selection=result["plan_selection"]))
            a,b = before["metrics"],after["metrics"]
            print(f"GGUF · report KL {a['kl_divergence']:.6f} → {b['kl_divergence']:.6f} · "
                  f"top-1 {a['top1_matches']} → {b['top1_matches']} / {a['positions']} "
                  f"({a['top1_agreement_pct']:.2f}% → {b['top1_agreement_pct']:.2f}%)",flush=True)
            if mode == "replace" and not replacement_allowed(result, prior["id"]):
                gate.update(meets_quality_gate=False, accepted=False)
            if not gate["meets_quality_gate"]:
                print("GGUF · 교체 기준 미충족 · 기존 파일 보존 · 저장 여부 확인 필요", flush=True)
            elif mode == "separate":
                print("GGUF · 교체 기준 충족 · 기존 파일 유지 · 새 파일로 저장",flush=True)
        _publish_bytes(winner,tmp,profile,result)
        return result
