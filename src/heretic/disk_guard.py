# SPDX-License-Identifier: AGPL-3.0-or-later
"""Worker-wide low disk stop. Keep checkpoint writes on the main thread."""
from __future__ import annotations

import _thread
import errno
import hashlib
import os
import queue
import re
import shutil
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .project_paths import ROOT

FLOOR = 1 << 30
EXIT_LOW_DISK = 75
_active = None
_replies = queue.Queue()


def disk_full(exc):
    return isinstance(exc, OSError) and (exc.errno == errno.ENOSPC or
                                         getattr(exc, "winerror", None) in (39, 112))


class Monitor:
    def __init__(self, notify, request=None):
        self.notify = notify
        self.request = request
        self.asked = False
        self.saving = False
        self.committed = False
        self.drive = ROOT.anchor
        self.journal = None
        self.paths = {ROOT.anchor: ROOT}
        self.primary = ROOT.anchor
        self.reserve = 0
        self.stop = threading.Event()
        self.low = threading.Event()
        self.lock = threading.Lock()

    def track(self, folder):
        path = Path(folder).resolve()
        while not path.is_dir() and path != path.parent:
            path = path.parent
        self.paths.setdefault(path.anchor, path)

    def signal(self, path, asynchronous=False):
        with self.lock:
            if self.low.is_set() or self.stop.is_set():
                return
            self.low.set()
            self.drive = path.anchor
            try:
                self.notify(str(path.anchor))
            finally:
                if asynchronous and not self.saving:
                    state = sys.modules.get("heretic.quant_plus_state")
                    if not state or not state.defer_pause():
                        _thread.interrupt_main()

    def check(self, asynchronous=False):
        for path in tuple(self.paths.values()):
            reserve = self.reserve if path.anchor == self.primary else 0
            if shutil.disk_usage(path).free <= FLOOR + reserve:
                self.signal(path, asynchronous)
                break
        if self.low.is_set() and not asynchronous:
            raise KeyboardInterrupt

    def poll(self):
        while not self.stop.wait(.25) and not self.low.is_set():
            try:
                self.check(asynchronous=True)
            except OSError:
                # An inaccessible path is not evidence of insufficient space.
                continue


def stopped():
    return bool(_active and _active.low.is_set())


def signal_full(path):
    if _active:
        _active.signal(path)


def committed():
    if stopped():
        _active.committed = True
        raise KeyboardInterrupt


def check(folder=None):
    if _active:
        if folder is not None:
            _active.track(folder)
        _active.check()


def journal(path):
    if _active:
        _active.journal = Path(path)
        check(_active.journal.parent)


def reply(path):
    _replies.put(path)


def output_request(**data):
    """Ask Ink for a result directory, without triggering the emergency stop."""
    if not _active or not _active.request:
        raise OSError(f"양자화 결과 저장 공간 부족 · {data['drive']} "
                      f"필요 {data['bytes']/2**30:.2f} GiB · 여유 {data['free']/2**30:.2f} GiB")
    _active.request(dict(kind="output", **data))
    path = _replies.get()
    if not path:
        print("양자화 저장 경로 선택을 취소했습니다.", flush=True)
        raise SystemExit(130)
    return path


def output_drive(folder):
    if _active:
        _active.primary = folder.anchor
        _active.track(folder)
        _active.check()


def _destination(text, drive, size):
    text = text.strip().strip('"')
    if not re.match(r"^[a-zA-Z]:[\\/]", text) or ":" in text[2:] or ".." in Path(text).parts:
        raise ValueError("absolute")
    folder = Path(text)
    if folder.resolve() != folder or folder.anchor.casefold() == drive.casefold():
        raise ValueError("drive")
    ancestor = folder
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir() or os.stat(ancestor).st_dev == os.stat(drive).st_dev:
        raise ValueError("drive")
    if shutil.disk_usage(ancestor).free < size + FLOOR:
        raise ValueError("space")
    dest = folder / ("Heretic-checkpoint-" + uuid4().hex)
    dest.mkdir(parents=True, exist_ok=False)
    if dest.resolve() != dest:
        raise ValueError("drive")
    return dest


def alternate(size, name, write, kind="step"):
    """Write only in a new directory. A bad path never consumes the live state."""
    guard = _active
    if guard is None or not guard.request:
        return None
    guard.asked = True
    error = ""
    while True:
        guard.request(dict(bytes=size, drive=guard.drive, kind=kind, error=error))
        text = _replies.get()
        if not text:
            return None
        try:
            folder = _destination(text, guard.drive, size)
        except (OSError, RuntimeError, ValueError) as exc:
            error = str(exc) if isinstance(exc, ValueError) else "path"
            continue
        path = folder / name
        try:
            write(path)
        except Exception as exc:
            if not isinstance(exc, OSError) and shutil.disk_usage(folder).free > size + FLOOR:
                raise
            error = "space" if disk_full(exc) else "write"
            continue
        print(f"HERETIC-DISK-SAVED {path}", flush=True)
        return path


def save_payload(job, path, size, write):
    """Serialize one inactive slot, retrying on another volume before releasing RAM."""
    if _active:
        _active.saving = True
    try:
        _save_payload(job, path, size, write)
    finally:
        if _active:
            _active.saving = False


def _save_payload(job, path, size, write):
    free = shutil.disk_usage(path.parent).free
    extra = max(0, size - (path.stat().st_size if path.is_file() else 0))
    if free >= extra + (FLOOR if _active else 64*2**20):
        try:
            write(path)
            job.state.get("external_slots", {}).pop(path.name, None)
            return
        except Exception as exc:
            if not disk_full(exc) and shutil.disk_usage(path.parent).free > size+FLOOR:
                raise
    if _active:
        _active.signal(path)
    saved = alternate(size, path.name, write)
    if not saved:
        raise OSError(errno.ENOSPC, "Not enough disk space. Previous checkpoint retained.")
    job.state.setdefault("external_slots", {})[path.name] = str(saved)


def save_tensors(job, path, tensors):
    from safetensors.torch import save_file
    def write(target):
        save_file(tensors, str(target))
        with target.open("r+b") as f:
            os.fsync(f.fileno())
    size = sum(t.nbytes for t in tensors.values()) + (1 << 20)
    save_payload(job, path, size, write)
    with payload(job, path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def payload(job, path):
    """External slots are read-only and verified by the stage's saved SHA-256."""
    saved = job.state.get("external_slots", {}).get(path.name)
    if not saved:
        return path
    p = Path(saved)
    if (not p.is_absolute() or p.name != path.name or p.resolve() != p or
            not re.fullmatch("Heretic-checkpoint-[a-f0-9]{32}", p.parent.name) or not p.is_file()):
        raise ValueError(f"Reconnect the drive containing {p}")
    return p


def backup(record, name):
    """Offer the last committed state if this stage cannot serialize in-flight work."""
    if not stopped() or _active.asked or _active.committed or not record.is_file():
        return
    def write(path):
        with record.open("rb") as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
    return alternate(record.stat().st_size, name, write, "last")


@contextmanager
def checkpoint_room(size):
    """Pause early enough for an optimizer snapshot larger than the floor."""
    monitor = _active
    if monitor is None:
        yield
        return
    old = monitor.reserve
    monitor.reserve = max(size, old)
    try:
        monitor.check()
        yield
    finally:
        monitor.reserve = old


@contextmanager
def watch(notify, request=None, *, choosing_output=False):
    global _active
    if _active is not None:
        raise RuntimeError("Disk guard already installed")
    guard = Monitor(notify, request)
    # A nearly full project disk must not close the picker before the worker
    # has had a chance to choose a different volume for its large files.
    if choosing_output and request and shutil.disk_usage(ROOT).free <= FLOOR:
        guard.paths.clear()
    _active = guard
    worker = threading.Thread(target=guard.poll, name="disk-guard", daemon=True)
    worker.start()
    try:
        guard.check()
        yield
    except BaseException as error:
        if disk_full(error):
            guard.signal(ROOT)
        if not guard.low.is_set():
            raise
    finally:
        guard.stop.set()
        worker.join()
        try:
            if guard.journal:
                backup(guard.journal, guard.journal.name)
        finally:
            _active = None
    if guard.low.is_set():
        print("디스크 공간 부족으로 작업을 중단했습니다. 공간을 확보한 뒤 마지막 저장 지점에서 재개하세요.",
              flush=True)
        raise SystemExit(EXIT_LOW_DISK)
