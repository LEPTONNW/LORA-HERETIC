# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared Windows Recycle Bin operation for explicitly staged directories."""

import ctypes as C
from ctypes import wintypes as W


def recycle(directory):
    """Ask the Windows Shell for an undoable delete. Never retry with unlink."""
    class FileOp(C.Structure):
        _fields_ = [
            ("hwnd", W.HWND), ("wFunc", W.UINT), ("pFrom", W.LPCWSTR),
            ("pTo", W.LPCWSTR), ("fFlags", W.WORD), ("aborted", W.BOOL),
            ("mappings", W.HANDLE), ("title", W.LPCWSTR),
        ]

    operation = C.windll.shell32.SHFileOperationW
    operation.argtypes = [C.POINTER(FileOp)]
    operation.restype = C.c_int
    # FO_DELETE, FOF_ALLOWUNDO, FOF_NOCONFIRMATION and FOF_WANTNUKEWARNING.
    # Keep the native warning if Windows cannot use the Recycle Bin.
    paths = C.create_unicode_buffer(str(directory) + "\0")
    request = FileOp(wFunc=3, pFrom=C.cast(paths, W.LPCWSTR), fFlags=0x40 | 0x10 | 0x4000)
    rc = operation(C.byref(request))
    if rc or request.aborted or directory.exists():
        raise OSError(f"휴지통 이동이 취소되었거나 실패했습니다 (Windows {rc}).")
