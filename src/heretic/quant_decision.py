# SPDX-License-Identifier: AGPL-3.0-or-later
"""A durable yes/no choice before releasing a completed GGUF candidate."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import queue
import sys
from pathlib import Path
from uuid import uuid4

_replies = queue.Queue()
STAGE = "save decision"


def receive(line):
    """A late click on one candidate must never resolve the next one."""
    parts = line.split()
    if len(parts) == 3 and parts[0] == "save-answer" and parts[2] in ("yes", "no", "later"):
        _replies.put((parts[1], parts[2]))


def disconnected():
    _replies.put((None, "later"))


def _ask(offer):
    metrics = offer["result"]["quality"]["metrics"]
    info = dict(id=offer["id"], output=offer["name"], stage=offer["stage"],
                terminal=offer["terminal"], kl=metrics["kl_divergence"],
                matches=metrics["top1_matches"], positions=metrics["positions"])
    if os.environ.get("HERETIC_INK_SAVE") == "1":
        print("HERETIC-SAVE " + json.dumps(info, separators=(",", ":"), allow_nan=False), flush=True)
        while True:
            try:
                key, reply = _replies.get(timeout=.25)
            except queue.Empty:
                continue
            if key is None or key == offer["id"]:
                return reply
    print(f"개선 기준 미충족 · {info['stage']} · report KL {info['kl']:.7f} · "
          f"Top-1 {info['matches']}/{info['positions']}\n{info['output']}.gguf", flush=True)
    if sys.stdin is None or not sys.stdin.isatty():
        return "later"
    while True:
        try:
            reply = input("기존 파일을 유지하고 별도 저장할까요? [Y] 예 / [N] 아니오 / [L] 나중에 ").strip().lower()
        except EOFError:
            return "later"
        if reply in ("y", "yes", "예"):
            return "yes"
        if reply in ("n", "no", "아니오"):
            return "no"
        if reply in ("l", "later", "나중에"):
            return "later"


def needs_decision(result):
    return (result.get("same_bpw_comparison", {}).get("passed") is False
            or result.get("repair", {}).get("comparison", {}).get("meets_quality_gate") is False)


def _offer(name, stage, slot, result, terminal):
    return dict(id=uuid4().hex, name=name, stage=stage, slot=slot,
                terminal=terminal, result=result)


def final(job, result):
    """The already verified publish.part survives EOF, exit and power loss."""
    plan = result.get("plan_selection", {})
    stage = plan.get("selected") or result.get("refinement", {}).get("selected") or "GGUF"
    offer = _offer(job.state["identity"]["name"], stage, "publish", result, True)
    job.save(STAGE, save_offer=offer)
    return resolve(job)


def stage_offer(job, stage, handle, result, quality, records, *, candidate=None):
    """Keep an evaluated but unselected KL/joint/scale result until answered."""
    from . import quantization as q

    ctx = getattr(job, "export_context", None)
    if not ctx:
        return None
    slot = job.other()
    if job.path(slot+".part") != Path(handle.name):
        raise ValueError("Unexpected intermediate GGUF slot")
    identity = job.state["identity"]
    mode = ctx["quality_mode"]
    suffix = f"-{stage}-{q.QUALITY_SUFFIX[mode]}"
    name = q.base_name(identity["name"])[:128-len(suffix)] + suffix
    target = q.destination(name, identity["profile"])
    if os.path.lexists(target) or os.path.lexists(target.with_suffix(".gguf.json")):
        name = name[:119-len(suffix)] + "-" + job.key[:8] + suffix
    item = copy.deepcopy(result)
    if candidate:
        item.update(candidate)
    item.update(ctx, quality=quality, plan_selection=dict(selected=stage, candidates=copy.deepcopy(records),
                selection_override="user_saved_stage", stage_job=job.key), sha256=job.seal(handle),
                size=os.fstat(handle.fileno()).st_size)
    return _offer(name, stage, slot, item, False)


def commit_stage(job, stage, offer, **values):
    # Commit the continuation and the pending decision together. Resume must
    # not run a subsequent stage over the slot before resolving this offer.
    if not offer:
        job.save(stage, **values)
        return
    offer["continuation"] = stage
    job.save(STAGE, save_offer=offer, **values)
    resolve(job)


def resolve(job):
    from . import quantization as q

    offer = job.state["save_offer"]
    terminal = offer["terminal"]
    result = offer["result"]
    automatic = terminal and "refinement" in result
    reply = "yes" if automatic else (offer.get("reply") or _ask(offer))
    if reply not in ("yes", "no"):
        print("GGUF · 저장 결정 보류 · 양자화 재개에서 다시 선택", flush=True)
        raise SystemExit(130)
    if reply == "no":
        if terminal:
            job.save("declined", save_declined=True, save_offer=None)
            raise SystemExit(3)
        job.save(offer["continuation"], save_offer=None)
        return None

    slot = offer["slot"]
    if slot != ("publish" if terminal else job.other()):
        raise ValueError("Invalid pending GGUF slot")
    identity = job.state["identity"]
    if (result["signature"] != identity["signature"] or result["profile"] != identity["profile"]
            or result["tokenizer"] != identity["tokenizer"]):
        raise ValueError("Pending GGUF does not match the original checkpoint")
    source = job.path(slot+".part")
    if automatic and source.is_file():
        # A collision may also appear during evaluation or after a pause.
        # Persist the exact destination before moving the sealed candidate.
        available = q.refine_target(offer["name"], identity["profile"])
        if available.stem != offer["name"]:
            offer["name"] = available.stem
            offer.pop("reply", None)
        if os.environ.get("HERETIC_INK_SAVE") == "1":
            print(f"HERETIC-REFINE-OUTPUT {available.stem}", flush=True)
    target = q.destination(offer["name"], result["profile"])
    side = target.with_suffix(".gguf.json")
    if not offer.get("reply"):
        if not source.is_file() or os.path.lexists(target) or os.path.lexists(side):
            raise FileExistsError(f"저장 경로를 확인하세요. 후보는 보존됩니다. {target}")
        offer["reply"] = "yes"
        job.save(STAGE, save_offer=offer)
    path = source if source.exists() else target
    if (not path.is_file() or not q.plain(path) or path.stat().st_nlink != 1
            or path.stat().st_size != result["size"]):
        raise ValueError("Invalid pending GGUF file")
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("Invalid GGUF header")
        f.seek(0)
        if hashlib.file_digest(f, "sha256").hexdigest() != result["sha256"]:
            raise ValueError("Pending GGUF checksum mismatch")
    if q.retain_tokenizer(q.ROOT / identity["source"]) != identity["tokenizer"]:
        raise ValueError("Tokenizer changed")
    result["save_decision"] = dict(choice="automatic" if automatic else "yes",
                                   mode="separate", stage=offer["stage"])
    if "repair" in result:
        result["repair"]["save_mode"] = "separate"
        if "comparison" in result["repair"]:
            result["repair"]["comparison"]["accepted"] = False
    if automatic:
        result["refinement"]["published"] = True
    if "same_bpw_comparison" in result:
        result["same_bpw_comparison"]["separate"] = True
    if path == source:
        if os.path.lexists(target) or os.path.lexists(side):
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
    q._publish_manifest(target, job.path("publish.partial.json"), result, recovering=True)
    if terminal:
        if automatic:
            # The session may release its scratch buffers only after both
            # files can be read back from the final catalog location.
            if (not target.is_file() or target.stat().st_size != result["size"]
                    or not side.is_file() or json.loads(side.read_bytes()) != json.loads(json.dumps(result))):
                raise ValueError("Refined GGUF or manifest verification failed")
        job.save("saved separately", save_published=True, save_offer=offer)
        if os.environ.get("HERETIC_INK_SAVE") == "1":
            print("HERETIC-SAVED-SEPARATE", flush=True)
        return result
    job.save(offer["continuation"], save_offer=None)
    return None
