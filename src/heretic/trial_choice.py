# SPDX-License-Identifier: AGPL-3.0-or-later
"""Windows startup and restart handling for the local layerwise study."""

import ctypes as C
import os
import re
import stat
from contextlib import contextmanager
from ctypes import wintypes as W
from pathlib import Path
from uuid import uuid4

from questionary import Choice

from .project_paths import ROOT, journal_path
from .tui_bridge import prompts as questionary
from .utils import print


@contextmanager
def study_lease(journal):
    """Protect the active study for the full run, including calibration."""
    # A pre-menu run does not have a lease, but it owns this temporary GGUF.
    if any(ROOT.glob(".heretic-trial-*.gguf")):
        raise RuntimeError("평가용 임시 GGUF가 사용 중입니다. 기존 Heretic 작업을 먼저 종료해 주세요.")
    try:
        fd = os.open(
            str(journal) + ".active",
            os.O_CREAT | os.O_EXCL | os.O_TEMPORARY | os.O_RDWR,
        )
    except FileExistsError as error:
        raise RuntimeError("같은 체크포인트를 다른 Heretic 작업에서 사용 중입니다.") from error
    try:
        yield
    finally:
        os.close(fd)


def choose_format(settings, previous):
    """A cancelled menu must leave the previous run untouched."""
    selected = questionary.select(
        "새 탐색의 거부율 평가와 최종 모델 병합에 사용할 가중치를 선택하세요.",
        choices=[
            Choice("Q8     (Q8_0)   · GPU + CPU", value="Q8_0"),
            Choice("NVFP4           · W4A8", value="NVFP4"),
            Choice("Q6     (Q6_K)   · GPU + CPU", value="Q6_K"),
            Choice("Q4     (Q4_K_M)", value="Q4_K_M"),
            Choice("BF16   원본      · 양자화 생략", value="BF16"),
            Choice("취소하고 종료", value=""),
        ],
        default=settings.trial_format or "NVFP4",
    ).ask()
    if not selected:
        return False
    if previous is not None:
        old = previous.trial_format or "BF16"
        print(f"[bold yellow]기존 {old} 탐색을 종료하고 {selected}로 새로 시작합니다.[/]")
        print("기존 Trial, 점수, 배치, 접두사와 해당 탐색의 레이어 후보가 초기화됩니다.")
        print("이전 체크포인트와 확인된 후보 폴더는 휴지통으로 이동합니다. "
              "원본 모델과 이미 내보낸 모델은 유지합니다.")
        if not questionary.confirm("기존 기록을 초기화하고 새로 시작할까요?", default=False).ask():
            print("취소했습니다. 기존 탐색은 그대로 유지됩니다.")
            return False
    settings.trial_format = selected
    settings.trial_batch_size = 0
    settings.layer_run_id = uuid4().hex
    return True


def _recycle(directory):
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


def _plain(path):
    return not (path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def recycle_previous(journal, previous):
    """Group the exact journal and its owned candidate bank into one undoable item."""
    root = Path(previous.study_checkpoint_dir).absolute()
    journal = Path(journal).absolute()
    expected = journal_path(root, previous.model)
    if (root.resolve(strict=True) != root or journal != expected
            or not journal.is_file() or not _plain(journal) or journal.stat().st_nlink != 1):
        raise ValueError("체크포인트의 경로 또는 연결 상태를 확인할 수 없습니다.")
    targets = [journal]
    # Old journals only recorded the bank after all calibration layers had
    # finished. Never guess which unowned directory to remove.
    modifiers = (previous.model_extra or {}).get("modifier", {})
    modifier = modifiers.get("StagedARA") or modifiers.get("LayerwiseARA", {})
    key = previous.layer_run_id or modifier.get("bank_id")
    if key:
        if not re.fullmatch(r"[0-9a-f]{32}|[0-9a-f]{64}", key):
            raise ValueError("Invalid layer cache identifier in checkpoint.")
        bank = root / "layers" / key
        if bank.exists():
            if (bank.resolve(strict=True) != bank or not bank.is_dir()
                    or not _plain(bank.parent) or not _plain(bank)):
                raise ValueError("Unsafe layer cache path.")
            for item in bank.iterdir():
                if (not _plain(item) or not item.is_file() or item.stat().st_nlink != 1
                        or not re.fullmatch(
                            r"shortlist\.json|(?:(?:layer|samples)-\d{4}|fit-[0-9a-f]{64})"
                            r"\.(?:safetensors|[0-9a-f]{32}\.partial)", item.name)):
                    raise ValueError(f"Unexpected file in layer cache: {item}")
            # Do not move a cache referenced from another study in this directory.
            shared = any(
                key.encode() in line
                for other in root.glob("*.jsonl") if other != journal and _plain(other)
                for line in _journal_lines(other)
            )
            if not shared:
                targets.append(bank)
    bundle = root / ("Heretic-previous-" + uuid4().hex)
    bundle.mkdir()
    moved = []
    try:
        if bundle.resolve(strict=True).parent != root or not _plain(bundle):
            raise ValueError("Unsafe checkpoint recovery path.")
        for path in targets:
            saved = path.rename(bundle / path.name)
            moved.append((path, saved))
        _recycle(bundle)
    except BaseException:
        for path, saved in reversed(moved):
            if saved.exists() and not path.exists():
                saved.rename(path)
        raise
    if any(path.exists() for path in targets):
        raise OSError("기존 탐색 기록을 분리하지 못했습니다.")


def _journal_lines(path):
    with path.open("rb") as stream:
        yield from stream
