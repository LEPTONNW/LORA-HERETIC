# SPDX-License-Identifier: AGPL-3.0-or-later
"""Let an Ink export use a different volume for its scratch files and results."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
from uuid import uuid4

from . import disk_guard, quant_locations

_OWNER = ".heretic-owner"
_LOCAL = {"state.json", "card.json", "state.json.new", "card.json.new", _OWNER}


def _space(folder):
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    if not folder.is_dir():
        raise ValueError("drive")
    return shutil.disk_usage(folder).free


class _NoRoom(ValueError):
    def __init__(self, free):
        super().__init__("space")
        self.free = free


def _announce(folder):
    print("HERETIC-OUTPUT-PATH", json.dumps(str(folder)), flush=True)


def _stage(folder, job):
    return quant_locations.validate_folder(folder / ".heretic-work" / job.key)


def restore(job):
    folder = quant_locations.validate_folder(Path(job.state["output_dir"]))
    stage = _stage(folder, job)
    owner = stage / _OWNER
    if (not owner.is_file() or owner.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or owner.stat().st_size != 32 or owner.read_text(encoding="ascii") != job.state["output_token"]):
        raise ValueError(f"저장 경로의 작업 폴더를 확인하세요. {stage}")
    job.folder = stage.resolve(strict=True)
    _announce(folder)


def _files(folder):
    # A paused job may already have sealed shards and calibration slots.
    # Copy only its own regular files and leave the old checkpoint usable
    # until the new one has been fully written and registered.
    if not folder.is_dir():
        return
    for current, dirs, names in os.walk(folder, onerror=_raise):
        parent = Path(current)
        for name in dirs + names:
            p = parent / name
            st = p.lstat()
            if st.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError("path")
            if name in dirs or (parent == folder and name in _LOCAL):
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                raise ValueError("path")
            yield p, st.st_size


def _raise(exc):
    raise exc


def _prepare(job, folder, names, files, required):
    folder = quant_locations.validate_folder(folder)
    from . import quantization as q
    if (folder.is_relative_to(job.folder) or folder.is_relative_to(q.MODEL)
            or folder.is_relative_to(q.OUTPUT) or folder.is_relative_to(q.ROOT / "cache")):
        raise ValueError("path")
    if any(os.path.lexists(folder / name) for name in names):
        raise ValueError("exists")
    free = _space(folder)
    if free < required:
        raise _NoRoom(free)
    stage = _stage(folder, job)
    if os.path.lexists(stage):
        raise ValueError("exists")
    stage.mkdir(parents=True, exist_ok=False)
    _stage(folder, job)
    token = uuid4().hex
    with (stage / _OWNER).open("x", encoding="ascii") as fp:
        fp.write(token)
        fp.flush()
        os.fsync(fp.fileno())
    for source, size in files:
        target = stage / source.relative_to(job.folder)
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst, 8 * 2**20)
            dst.flush()
            os.fsync(dst.fileno())
            if dst.tell() != size:
                raise OSError("Incomplete checkpoint copy")
    return stage.resolve(strict=True), token


def reserve(job, name, profile, required, *, companions=()):
    """required is the additional space, including the caller's safety margin."""
    from . import quantization as q
    q._validate_name(name)
    required = max(disk_guard.FLOOR + 1, int(required))
    free = _space(job.folder)
    if free >= required:
        disk_guard.output_drive(job.folder)
        return
    files = list(_files(job.folder))
    required += sum(size for _, size in files)
    names = (name + ".gguf", name + ".gguf.json", *companions)
    drive = Path(job.state.get("output_dir", job.folder)).anchor
    error = ""
    while True:
        text = disk_guard.output_request(drive=drive, profile=profile, bytes=required,
                                         free=free, error=error)
        try:
            folder = Path(text.strip().strip('"'))
            stage, token = _prepare(job, folder, names, files, required)
        except _NoRoom as exc:
            free, drive, error = exc.free, folder.anchor, "space"
            continue
        except ValueError as exc:
            error = str(exc) if str(exc) in {"absolute", "drive", "exists"} else "path"
            continue
        except (OSError, RuntimeError) as exc:
            error = "space" if disk_guard.disk_full(exc) else "write"
            continue
        break
    job.folder = stage
    job.state.update(output_dir=str(folder), output_token=token)
    if "identity" in job.state:
        job.save()
    _announce(folder)
    disk_guard.output_drive(stage)
    if job.state.get("identity", {}).get("prior"):
        print("HERETIC-SAVED-SEPARATE", flush=True)
