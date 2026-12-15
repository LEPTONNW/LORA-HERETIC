# SPDX-License-Identifier: AGPL-3.0-or-later
"""One reusable GSQ activation set per project. Called under the quantization lease."""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
from pathlib import Path
from uuid import uuid4

from .project_paths import ROOT

_ID = re.compile(r"[0-9a-f]{64}")
_LAYERS = {f"activation-{i:02}" for i in range(60)} | {"head"}
_TENSORS = {f"{name}.safetensors" for name in _LAYERS | {"calibration_ids"}}
_PAYLOAD = _TENSORS | {f"{name}.partial" for name in _LAYERS}
_PENDING = ".gsq-capture.pending"
_RESERVE = 26 * 2**30


def _check_directory(folder: Path):
    root = ROOT / "cache" / "gsq31"
    if (folder.parent != root or not _ID.fullmatch(folder.name)
            or folder.resolve(strict=True) != folder or not folder.is_dir()):
        raise ValueError(f"Invalid GSQ cache directory: {folder}")
    for path in (root.parent, root, folder):
        if path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Linked GSQ cache directory: {path}")


def _regular(path):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Unsafe GSQ cache entry: {path}")
    return info


def _manifest(folder):
    path = folder / "capture.json"
    if not os.path.lexists(path):
        return None
    if _regular(path).st_size > 1024**2:
        raise ValueError(f"Invalid capture manifest: {path}")
    data = json.loads(path.read_bytes())
    if (not isinstance(data, dict) or data.get("schema") != 2 or data.get("layers") != 60
            or not _ID.fullmatch(str(data.get("signature")))):
        raise ValueError(f"Invalid capture manifest: {path}")
    return data["signature"]


def delete_measurements(work: Path, signature: str, profiles) -> int:
    """Permanently delete only this capture's shared measurements and default plans."""
    _check_directory(work)
    if _manifest(work) != signature or not _complete(_files(work)):
        raise ValueError(f"민감도 기록과 원본 모델을 확인할 수 없습니다. {work}")

    names = {"sensitivity.json", *(f"sensitivity-{i:02}.json" for i in range(61))}
    names.update(f"plan-{profile}.json" for profile in profiles)
    names.update(f"guard-{mode}-{i:02}.json" for mode in ("balanced","high") for i in range(61))
    # Only direct children, never saved GGUF reports or per-job repair directories.
    selected = {p.name: _regular(p) for p in work.iterdir() if p.name in names}
    if not selected:
        return 0

    bundle = work / f"GSQ-{work.name[:12]}-{uuid4().hex}"
    bundle.mkdir()
    moved = []
    try:
        for name in selected:
            (work / name).rename(bundle / name)
            moved.append(name)
        _check_directory(work)
        if (bundle.resolve(strict=True) != bundle
                or bundle.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or {p.name for p in bundle.iterdir()} != selected.keys()):
            raise ValueError(f"Invalid measurement bundle: {bundle}")
        for name, previous in selected.items():
            now = _regular(bundle / name)
            if (not os.path.samestat(previous, now) or previous.st_size != now.st_size
                    or previous.st_mtime_ns != now.st_mtime_ns or os.path.lexists(work / name)):
                raise ValueError(f"GSQ measurement changed during reset: {name}")
        # Stage and validate every entry before the first irreversible operation.
        # Invalidate the completion marker first if deletion is interrupted.
        for name in sorted(selected, key=lambda n: n != "sensitivity.json"):
            path = bundle / name
            path.unlink()
            if os.path.lexists(path):
                raise OSError(f"측정 기록 영구 삭제를 확인할 수 없습니다. {path}")
        bundle.rmdir()
    except BaseException:
        if os.path.lexists(bundle) and bundle.resolve() == bundle:
            for name in reversed(moved):
                if os.path.lexists(bundle / name) and not os.path.lexists(work / name):
                    (bundle / name).rename(work / name)
            if not any(bundle.iterdir()):
                bundle.rmdir()
        raise
    return len(selected)


def _files(folder):
    # Never descend into repairs, manual allocations or any other subdirectory.
    return {p.name: _regular(p) for p in folder.iterdir() if p.name in _PAYLOAD}


def _complete(files):
    return files.keys() == _TENSORS and all(s.st_size > 0 for s in files.values())


def _release(folder, files):
    _check_directory(folder)
    freed = 0
    for name, previous in files.items():
        if name not in _PAYLOAD:
            raise ValueError(f"Unexpected GSQ filename: {name}")
        path = folder / name
        now = _regular(path)
        if (not os.path.samestat(previous, now) or previous.st_size != now.st_size
                or previous.st_mtime_ns != now.st_mtime_ns):
            raise ValueError(f"GSQ cache changed during cleanup: {path}")
        path.unlink()
        freed += now.st_size
    if freed:
        print(f"GSQ · 이전 임시 텐서 {len(files)}개 정리 · {freed / 2**30:.2f} GiB · "
              f"{folder.name[:12]}", flush=True)


def _discard_incomplete(folder, files, pending):
    _release(folder, files)
    if pending is not None:
        _regular(pending)
        pending.unlink()


def ensure_capture(work: Path, signature: str, build):
    """Keep the previous complete set until a successful capture when space permits."""
    _check_directory(work)
    older = []
    reuse = False
    others = [p for p in work.parent.iterdir() if p != work and _ID.fullmatch(p.name)]
    for folder in [work, *others]:
        try:
            _check_directory(folder)
            pending = folder / _PENDING
            unfinished = os.path.lexists(pending)
            if unfinished and (_regular(pending).st_size != 64 or pending.read_bytes() != folder.name.encode()):
                raise ValueError(f"Invalid GSQ marker: {pending}")
            files = _files(folder)
            if not files and not unfinished and folder != work:
                continue
            saved = _manifest(folder)
            if folder == work and saved is not None and saved != signature:
                raise ValueError(f"GSQ 캐시의 원본 모델이 다릅니다. {folder}")
            if files and not (saved or unfinished):
                raise ValueError(f"Unrecognized GSQ files: {folder}")
            if not unfinished:
                # A stale partial must not invalidate a complete committed capture.
                leftovers = {k: files.pop(k) for k in files.keys() - _TENSORS}
                if leftovers:
                    _release(folder, leftovers)
            if unfinished or (files and not _complete(files)):
                _discard_incomplete(folder, files, pending if unfinished else None)
            elif files:
                if folder == work:
                    reuse = True
                else:
                    older.append((folder, files))
        except (OSError, ValueError) as error:
            if folder == work:
                raise
            print(f"GSQ · 확인할 수 없는 캐시 보존 · {error}", flush=True)

    if reuse:
        print("GSQ · calibration cache 61/61", flush=True)
    else:
        free = shutil.disk_usage(work).free
        if free < _RESERVE:
            reclaimable = sum(f.st_size for _, files in older for f in files.values())
            if free + reclaimable >= _RESERVE:
                for folder, files in older:
                    _release(folder, files)
                older.clear()
            if shutil.disk_usage(work).free < _RESERVE:
                raise OSError("GSQ 보정 캐시에 약 26 GiB의 여유 공간이 필요합니다.")

        pending = work / _PENDING
        with pending.open("xb") as marker:
            marker.write(work.name.encode())
        try:
            build()
            if _manifest(work) != signature or not _complete(_files(work)):
                raise ValueError("GSQ 보정 결과가 완성되지 않았습니다.")
        except BaseException:
            # Leave the marker for a retry if Windows still has a file open.
            try:
                _check_directory(work)
                _discard_incomplete(work, _files(work), pending)
            except (OSError, ValueError) as error:
                print(f"GSQ · 다음 보정 때 임시 텐서 정리 재시도 · {error}", flush=True)
            raise
        pending.unlink()
    for folder, files in older:
        try:
            _release(folder, files)
        except (OSError, ValueError) as error:
            print(f"GSQ · 다음 보정 때 이전 캐시 정리 재시도 · {error}", flush=True)
