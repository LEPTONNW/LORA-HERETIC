# SPDX-License-Identifier: AGPL-3.0-or-later
"""Durable local checkpoints, including a separate phase leader during RCO."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from contextlib import contextmanager
from uuid import uuid4

from .project_paths import ROOT
from .quant_budget import OLD_IQ2_M, canonical

HOME = ROOT / "cache" / "quant-resume"
VERSION = 1
active = None
FILES = ("lion0.bin", "lion1.bin", "a.part", "b.part", "stream0.bin", "stream1.bin", "options.bin", "encoder.json", "publish.part", "publish.partial.json")
FILES += ("scale-teacher.bin", "scale0.bin", "scale1.bin", "codes.part", "residuals.bin")
FILES += ("refine-grad0.bin", "refine-grad1.bin")
FILES += ("iq-power0.bin", "iq-power1.bin")
FILES += ("c.part", "archive.part", "archive.partial.json")
FILES += ("qwen4-cal-0.bin", "qwen4-cal-1.bin")
FILES += ("header.bin",)


def _path(folder, name):
    p = folder / name
    if p.resolve() != p or (p.exists() and (not p.is_file() or p.stat().st_nlink != 1)):
        raise ValueError("Unsafe quantization checkpoint path")
    return p


def _json(path, obj):
    temporary = _path(path.parent, path.name+".new")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def _resumable(args):
    if len(args) < 3:
        return False
    if args[0] == "--quality":
        from .quant_refine_mix import MODES
        return args[1] in ("fast", "balanced", "high", "high_plus", *MODES)
    return not args[0].startswith("--") or args[0] in (
        "--measure-quality", "--bpw", "--fresh-measurements", "--replace-approved", "--save-separate",
        "--nvfp4-mode")


def _quality(args):
    return args[1] if args[0] in ("--quality", "--measure-quality") else "fast"


def progress(**data):
    """Map embedded Refine telemetry to the parent workflow's final stage."""
    if getattr(active, "post_active", False):
        if data.get("phase") == "Refine":
            data["phase"] = "Scale"
        elif data.get("phase") in ("Prep", "Verify", "Save"):
            return
    if os.environ.get("HERETIC_INK_PROGRESS") == "1":
        print("HERETIC-QUANT " + json.dumps(data, separators=(",", ":")), flush=True)


def report_point(tag, quality):
    """Send only the three held-out metrics, including on checkpoint replay."""
    if os.environ.get("HERETIC_INK_PROGRESS") != "1" or not isinstance(quality, dict):
        return
    metrics = quality.get("report_metrics") or quality.get("metrics")
    if not isinstance(metrics, dict):
        return
    nmse = quality.get("report_mean_hidden_nmse")
    if nmse is None:
        layers = quality.get("layers")
        if not layers or not all(isinstance(r, dict) and isinstance(r.get("hidden_state_nmse"),
                                                                 (int, float)) for r in layers):
            return
        nmse = math.fsum(r["hidden_state_nmse"] for r in layers) / len(layers)
    values = metrics.get("kl_divergence"), metrics.get("top1_agreement_pct"), nmse
    if all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        progress(report=dict(tag=str(tag), kl=values[0], top1=values[1], nmse=values[2]))


def guard_point(row):
    check = row.get("guard")
    if check and os.environ.get("HERETIC_INK_PROGRESS") == "1":
        progress(calibration=dict(step=row["global_step"],loss=row["kl"]),
                 guard=dict(step=row["global_step"],kl=check["retained"]["kl"],
                            accepted=check["accepted"]))


def pending():
    if not HOME.is_dir() or HOME.resolve() != HOME:
        return []
    items = []
    for folder in HOME.iterdir():
        if not re.fullmatch("[a-f0-9]{32}", folder.name):
            continue
        try:
            card = json.loads(_path(folder, "card.json").read_bytes())
            if card["status"] != "done" and card["id"] == folder.name:
                if "profile" in card:
                    card["profile"] = canonical(card["profile"])
                items.append(card)
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return sorted(items, key=lambda r: r["updated"], reverse=True)


def _read_legacy_profile(state):
    """Normalize profile fields in memory. Never rewrite filenames, receipts or tensors."""
    if state.get("identity", {}).get("profile") != OLD_IQ2_M:
        return
    args = state.get("args", [])
    if len(args) >= 3 and args[-2] == OLD_IQ2_M:
        args[-2] = canonical(args[-2])

    def visit(record):
        if isinstance(record, dict):
            if record.get("profile") == OLD_IQ2_M:
                record["profile"] = canonical(record["profile"])
            for value in record.values():
                visit(value)
        elif isinstance(record, list):
            for item in record:
                visit(item)

    visit(state)


class Job:
    def __init__(self, key, args=None):
        if not re.fullmatch("[a-f0-9]{32}", key):
            raise ValueError("Invalid resume key")
        self.folder = HOME / key
        self.key = key
        if self.folder.resolve() != self.folder:
            raise ValueError("Invalid checkpoint folder")
        if args is not None:
            self.state = dict(version=VERSION, args=args, elapsed=0., slot=None, stage="setup")
        else:
            self.state = json.loads(self.path("state.json").read_bytes())
            if "external_state" in self.state:
                from .disk_guard import payload
                pointer = self.state
                self.state = {"external_slots": {"state.json":pointer["external_state"]}}
                data = payload(self, self.path("state.json")).read_bytes()
                if hashlib.sha256(data).hexdigest() != pointer["sha256"]:
                    raise ValueError("External checkpoint checksum mismatch")
                self.state = json.loads(data)
            _read_legacy_profile(self.state)
            if self.state["version"] != VERSION or self.state["stage"] == "done":
                raise ValueError("Incompatible or finished checkpoint")
            if self.state.get("output_dir"):
                from .quant_storage import restore
                restore(self)
            if os.environ.get("HERETIC_INK_PROGRESS") == "1":
                current = self.state.get("post_state") or self.state
                report_point("baseline", current.get("refine_initial"))
                rows = (current.get("w4a16", {}).get("comparisons") or
                        current.get("refine_history") or current.get("records") or [])
                if isinstance(rows, list):
                    for entry in rows[-64:]:
                        if isinstance(entry, dict) and entry.get("report_metrics"):
                            report_point(entry.get("tag", "GGUF"), entry)
                if current.get("kl_calibration",{}).get("guard"):
                    recent = current.get("scale_progress",{}).get("history") or (
                        rows[-1].get("steps") if rows else [])
                    if recent:
                        guard_point(recent[-1])
        self.start = time.monotonic() - self.state["elapsed"]

    def path(self, name):
        # Keep the small resume index on the project disk. All other slots
        # belong on the same volume as the final GGUF for atomic publication.
        return _path(HOME / self.key if name in ("state.json", "card.json") else self.folder, name)

    def save(self, stage=None, **values):
        from . import disk_guard
        self.state.update(values)
        if stage:
            self.state["stage"] = stage
        self.state["elapsed"] = time.monotonic()-self.start
        path = self.path("state.json")
        try:
            _json(path, self.state)
        except OSError as exc:
            if not disk_guard.disk_full(exc):
                raise
            disk_guard.signal_full(path)
            data = json.dumps(self.state, ensure_ascii=False, allow_nan=False).encode()
            external = disk_guard.alternate(len(data), "state.json", lambda p: _json(p, self.state))
            if not external:
                raise
            _json(path, dict(external_state=str(external), sha256=hashlib.sha256(external.read_bytes()).hexdigest()))
        if "identity" in self.state:
            title = self.state["identity"]
            args = self.state["args"]
            plus = args[:3] == ["--quality", "high_plus", "--gsq-percent"]
            _json(self.path("card.json"), dict(id=self.key, updated=time.time(),
                  quality=_quality(args), gsq_percent=int(args[3]) if plus else None,
                  name=title["name"], profile=title["profile"], source=title["source"],
                  nvfp4_mode=self.state.get("nvfp4_mode"),
                  refine_output=self.state.get("refine_output"),
                  output_dir=self.state.get("output_dir"),
                  prior=title["prior"], protect_ara=bool(self.state.get("ara_protection")),
                  save_only=bool((self.state.get("save_offer") or {}).get("terminal")),
                  replace="--replace-approved" in self.state["args"], status=self.state["stage"],
                  elapsed=int(self.state["elapsed"])))
        disk_guard.committed()
        if "identity" in self.state:
            progress(checkpoint=True)

    def bind(self, source, profile, name, signature, tokenizer, work, allocator, prior):
        identity = dict(source=source, profile=profile, name=name, signature=signature,
                        tokenizer=tokenizer, work=work.name, allocator=allocator, prior=prior)
        if self.state.get("identity", identity) != identity:
            raise ValueError("원본·토크나이저·배정기 또는 기준 GGUF가 변경되어 재개할 수 없습니다.")
        if "identity" not in self.state:
            (HOME / self.key).mkdir(parents=True, exist_ok=False)
        self.save(identity=identity)
        progress(status=self.state["stage"], progress=dict(
            scale=bool(self.state.get("post_recipe") or self.state.get("scale_kl_recipe")),
            second=bool(self.state.get("quality_policy")) and _quality(self.state["args"]) != "fast",
            repair=bool(prior),
            lionSteps=((self.state.get("gsq_plus") or {}).get("steps")
                       or (self.state.get("block_schedule") or {}).get("steps")
                       or ((self.state.get("joint_calibration") or {}).get("tokens", 0)+4095)//4096
                       or None)))

    def open(self, stack, slot, *, keep=False):
        if slot not in ("a", "b", "c"):
            raise ValueError("Unknown scratch slot")
        path = self.path(slot+".part")
        return stack.enter_context(path.open("r+b" if keep else "w+b"))

    def other(self):
        # The best RCO candidate can differ from the overall winner. Neither
        # may be overwritten until the phase snapshot is durably published.
        protected = (self.state.get("stage_best") or {}).get("slot")
        offered = self.state.get("post_offer_slot")
        if offered in ("a","b","c") and offered not in (self.state["slot"],protected):
            return offered
        return next(s for s in ("a","b","c") if s not in (self.state["slot"], protected))

    def free_slots(self):
        return sum(p.stat().st_size for name in ("a.part", "b.part", "c.part", "publish.part", "archive.part")
                   if (p := self.path(name)).exists())

    def seal(self, handle):
        handle.flush()
        os.fsync(handle.fileno())
        handle.seek(0)
        return hashlib.file_digest(handle, "sha256").hexdigest()

    def finish(self):
        if self.state.get("archive_pending") or self.state.get("stage_best"):
            raise RuntimeError("단계별 GGUF 보존이 완료되지 않았습니다.")
        if self.state.get("save_offer") and not self.state.get("save_published"):
            raise RuntimeError("GGUF 저장 결정이 남아 있습니다.")
        self.save("done")
        # Only release this job's own scratch buffers after successful publication.
        for name in FILES:
            path = self.path(name)
            if path.is_file():
                with path.open("r+b") as f:
                    f.truncate(0)
        _json(self.path("state.json"), dict(version=VERSION, stage="done"))


@contextmanager
def session(args):
    global active
    if args[:1] in (["--resume"], ["--resume-replace"]):
        if len(args) != 2:
            raise ValueError("Expected one checkpoint key")
        job = Job(args[1])
        saved = job.state["args"]
        if not _resumable(saved) or (("--replace-approved" in saved) !=
                                                    (args[0] == "--resume-replace")):
            raise ValueError("재개할 작업의 저장 방식을 확인하세요.")
        args = saved
        print(f"GGUF · resume · {job.state['stage']}", flush=True)
    elif _resumable(args):
        job = Job(uuid4().hex, list(args))
    else:
        job = None
    active = job
    try:
        try:
            yield args
            from .disk_guard import stopped
            if stopped():
                raise KeyboardInterrupt
        except SystemExit as exc:
            if job and exc.code == 3 and job.state.get("save_declined") is True:
                job.finish()
            raise
        except BaseException as exc:
            from . import disk_guard
            if job and (disk_guard.stopped() or disk_guard.disk_full(exc)):
                disk_guard.signal_full(job.folder)
                # Never serialize a half-edited in-memory plan over a sealed slot.
                # This small record references the worker's local data files.
                disk_guard.backup(job.path("state.json"), "state.json")
            raise
        else:
            if job and "identity" in job.state:
                job.finish()
    finally:
        active = None


def encoder_progress(file, plan, tuning):
    """Continue only the current, uncommitted candidate. The incumbent stays immutable."""
    if active is None or not (getattr(tuning, "resume_encoder", False)
                              or (active.state.get("fast_save") and "encoding" in active.state)):
        return None
    digest = hashlib.sha256(json.dumps(plan["plan"], sort_keys=True).encode()).hexdigest()
    key = [active.state["encoding"], digest]
    path = active.path("encoder.json")
    prior = {}
    if path.is_file() and path.stat().st_size:
        prior = json.loads(path.read_bytes())
    valid = prior.get("key") == key and prior["offset"] <= os.fstat(file.fileno()).st_size
    if valid:
        print(f"GGUF · resume tensor {prior['count']}", flush=True)
    else:
        prior = {"count": 0, "offset": 0, "audit": {}}
    file.seek(0)
    file.truncate(prior["offset"])
    def commit(count, audit):
        file.flush()
        os.fsync(file.fileno())
        _json(path, dict(key=key, count=count, offset=file.tell(), audit=audit))
    return prior, commit
