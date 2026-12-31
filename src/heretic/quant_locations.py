# SPDX-License-Identifier: AGPL-3.0-or-later
"""Project-local, per-file index of GGUF exports saved on another drive."""
from __future__ import annotations

import hashlib
import json
import re
import stat
from pathlib import Path


def _directory(folder: Path) -> None:
    """Reject links at every existing level, including junctions and broken links."""
    if not folder.is_absolute() or not re.fullmatch(r"[A-Za-z]:", folder.drive):
        raise ValueError("absolute")
    for part in folder.parts[1:]:
        if (part.endswith((" ", ".")) or Path(part).is_reserved()
                or re.search(r'[<>:"/\\|?*\x00-\x1f]', part)):
            raise ValueError("path")
    for path in (*reversed(folder.parents), folder):
        try:
            info = path.lstat()
        except FileNotFoundError:
            break
        if (info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or not stat.S_ISDIR(info.st_mode)):
            raise ValueError("path")


def validate_folder(folder: Path) -> Path:
    """Validate a user-provided absolute folder, including a yet-to-be-created one."""
    from . import quantization as q

    folder = Path(folder)
    _directory(folder)
    if (folder.is_relative_to(q.QUANTIZATION)
            or folder.resolve().is_relative_to(q.QUANTIZATION.resolve())):
        raise ValueError("path")
    return folder


def _regular(path: Path) -> bool:
    info = path.lstat()
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and not info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _marker(path: Path, profile: str) -> str:
    from . import quantization as q

    if path.suffix.lower() != ".gguf" or profile not in q.PROFILES:
        raise ValueError("path")
    q._validate_name(path.stem)
    identity = profile + "|" + path.as_posix().casefold()
    return hashlib.sha256(identity.encode("utf-8")).hexdigest() + ".json"


def register(path: Path, profile: str) -> None:
    """Reserve the listing before publication. The GGUF and receipt appear last."""
    from . import quantization as q
    from .quant_resume import _json

    path = Path(path)
    index = q.QUANTIZATION / ".locations"
    marker = index / _marker(path, profile)
    folder = validate_folder(path.parent)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    for item in (path, path.with_suffix(".gguf.json")):
        try:
            if not _regular(item):
                raise ValueError("path")
        except FileNotFoundError:
            pass
    _directory(index)
    index.mkdir(parents=True, exist_ok=True)
    _directory(index)
    if marker.exists() and not _regular(marker):
        raise ValueError("path")
    _json(marker, {"profile": profile, "path": str(path)})


def entries():
    """Never enumerate the selected output directories or trust paths from HTTP."""
    from . import quantization as q

    index = q.QUANTIZATION / ".locations"
    try:
        _directory(index)
        markers = sorted(index.glob("*.json"))
    except (OSError, RuntimeError, ValueError):
        return
    for marker in markers:
        try:
            if (not re.fullmatch(r"[a-f0-9]{64}\.json", marker.name)
                    or not _regular(marker) or marker.stat().st_size > 131072):
                continue
            data = json.loads(marker.read_bytes())
            profile, path = data["profile"], Path(data["path"])
            if _marker(path, profile) != marker.name:
                continue
            validate_folder(path.parent)
            if _regular(path) and _regular(path.with_suffix(".gguf.json")):
                yield profile, path
        except (OSError, RuntimeError, TypeError, ValueError, KeyError):
            # Disconnected drives and damaged index records do not hide other models.
            continue
