# SPDX-License-Identifier: AGPL-3.0-or-later
"""Windows study ownership. A power loss can leave a delete-on-close marker."""

import os
import stat
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


@contextmanager
def _idle_marker(path: Path):
    import _winapi
    import msvcrt

    # A live study always has this file open for reading and writing. Only
    # share DELETE so we may rename a verified orphan while holding the file.
    # OPEN_REPARSE_POINT prevents a substituted link from opening its target.
    share_delete = 0x4
    open_reparse_point = 0x00200000
    handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, share_delete,
                                0, _winapi.OPEN_EXISTING, open_reparse_point, 0)
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise
    try:
        info = os.fstat(fd)
        named = path.lstat()
        if (not path.name.endswith(".jsonl.active") or not stat.S_ISREG(info.st_mode)
                or named.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or info.st_size or info.st_nlink != 1 or not os.path.samestat(info, named)):
            raise OSError(f"Unrecognized study marker: {path}")
        yield
    finally:
        os.close(fd)


def marker_busy(path: Path) -> bool:
    """Probe only. Never rename anything from the periodic status reader."""
    try:
        with _idle_marker(path):
            return False
    except FileNotFoundError:
        return False
    except OSError:
        # A sharing violation, denied access or an unexpected file must block.
        return True


def acquire_marker(journal) -> int:
    """Keep atomic exclusive creation, even when two recovery attempts race."""
    path = Path(str(journal) + ".active")
    flags = os.O_CREAT | os.O_EXCL | os.O_TEMPORARY | os.O_RDWR
    try:
        return os.open(path, flags)
    except FileExistsError:
        pass
    try:
        with _idle_marker(path):
            # Preserve the orphan separately and keep it out of both globs.
            path.rename(path.with_suffix(f".interrupted-{uuid4().hex}.lock-backup"))
    except FileNotFoundError:
        pass  # Its owner closed the handle while we were probing.
    except OSError as exc:
        raise FileExistsError(f"Cannot claim study marker: {path}") from exc
    return os.open(path, flags)
