# SPDX-License-Identifier: AGPL-3.0-or-later
"""Project paths shared by the Windows launchers, TUI, training and web chat."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path, PureWindowsPath

from .qwen4_runtime import is_qwen4

# Launchers always import from <folder containing Heretic_TUI.bat>/src.
# A shortcut's working directory and the drive letter are irrelevant.
ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models"
OUTPUT = ROOT / "output"
QUANTIZATION = ROOT / "quantization"
QUANT_TOOLS = ROOT / "양자화도구"
CHECKPOINTS = ROOT / "checkpoints_layerwise"
STAGED = CHECKPOINTS / "staged"
LOCAL_RUNTIME = ROOT / "trial-chat" / "runtime"
PROJECT_ID = hashlib.sha256(str(ROOT).casefold().encode("utf-8")).hexdigest()


def missing_model_file(folder: Path) -> str:
    """Check tokenizer files and shard names without loading weights or initializing CUDA."""
    def present(path):
        return path.is_file() and path.stat().st_size > 0

    name = "config.json"
    try:
        if not present(folder / name):
            return name
        try:
            qwen4 = is_qwen4(folder)
        except (ValueError, AttributeError):
            qwen4 = False
        tokenizer = ("tiktoken.model", "encoding_qwen4.py", "tokenization_qwen4.py",
                     "tokenizer_config.json") if qwen4 else ("tokenizer.json",)
        for name in tokenizer:
            if not present(folder / name):
                return name
        name = "model.safetensors.index.json"
        index = folder / name
        if not index.exists():
            return "" if present(folder / "model.safetensors") else name
        weights = json.loads(index.read_bytes())["weight_map"]
        if not isinstance(weights, dict) or not weights:
            return name
        for shard in set(weights.values()):
            if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
                return name
            if not present(folder / shard):
                return shard
    except (OSError, KeyError, TypeError, ValueError):
        return name
    return ""


def export_directory_in_use(folder: Path) -> bool:
    """Allow the repository's empty output marker, but never ignore user files."""
    if not folder.exists():
        return False
    if not folder.is_dir():
        return True
    for item in folder.iterdir():
        if folder == OUTPUT and item.name == ".gitkeep":
            info = item.lstat()
            if (stat.S_ISREG(info.st_mode) and info.st_size == 0
                    and not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)):
                continue
        return True
    return False


def tools_directory() -> Path:
    """Keep the original shared tool cache optional on this machine."""
    override = os.environ.get("HERETIC_LLAMA_TOOLS")
    if override:
        return ROOT / override
    for path in (QUANT_TOOLS, ROOT.parent / "양자화도구"):
        if path.is_dir():
            return path
    return LOCAL_RUNTIME


def old_filename(model: str) -> str:
    return "".join(c if c.isalnum() or c in "_-" else "--" for c in model) + ".jsonl"


def project_study(directory, model) -> bool:
    return (Path(directory).absolute() in (STAGED, CHECKPOINTS)
            and Path(model).absolute() == MODEL)


def journal_path(directory, model) -> Path:
    """Reuse an existing journal in place, including pre-move path-encoded names."""
    folder = Path(directory).absolute()
    if not project_study(folder, model):
        return folder / old_filename(str(model))
    portable = folder / "models.jsonl"
    matches = []
    for path in (portable, *folder.glob("*--models.jsonl")):
        # Only drive-rooted and UNC paths had these prefixes in old_filename.
        # A manually named backup must never be selected for resume or restart.
        if path != portable and not re.match(r"(?:[A-Za-z])?----", path.name):
            continue
        if not path.is_file():
            continue
        info = path.lstat()
        if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"연결된 체크포인트 파일은 사용할 수 없습니다. {path}")
        if info.st_size:
            matches.append(path)
    if len(matches) > 1:
        names = ", ".join(sorted(p.name for p in matches))
        raise ValueError(f"{folder}에 models 체크포인트가 여러 개 있습니다. 사용할 기록을 확인하세요. {names}")
    return matches[0] if matches else portable


def active_journal() -> Path:
    staged = journal_path(STAGED, MODEL)
    if staged.is_file() and staged.stat().st_size:
        return staged
    legacy = journal_path(CHECKPOINTS, MODEL)
    return legacy if legacy.is_file() and legacy.stat().st_size else staged


def staged_journal() -> Path:
    return journal_path(STAGED, MODEL)


def checkpoint_model(saved: str, current, journal, signature: str | None) -> str:
    """Bind only a project-local models record to this project's model.

    Do not open the stored absolute path, even when the old folder still exists.
    The caller also checks the recorded model signature against the local shards.
    """
    path = Path(journal).absolute()
    if not project_study(path.parent, current):
        if Path(saved).resolve() != Path(current).resolve():
            raise ValueError("현재 모델과 이전 탐색의 모델 경로가 다릅니다.")
        return str(current)
    previous = PureWindowsPath(saved)
    if previous == PureWindowsPath("models"):
        return str(MODEL)
    if (not previous.is_absolute() or previous.name.lower() != "models"
            or path.name.casefold() != old_filename(saved).casefold()):
        raise ValueError("체크포인트의 모델 경로와 파일 이름이 일치하지 않습니다.")
    if previous != PureWindowsPath(MODEL) and not signature:
        raise ValueError("이전 모델의 확인 정보가 없어 이동한 체크포인트를 연결할 수 없습니다.")
    return str(MODEL)


def study_settings(settings, portable: bool) -> str:
    """Only the journal uses a relative reference. Runtime paths stay absolute."""
    if portable:
        settings = settings.model_copy(update={"model": "models"})
    return settings.model_dump_json()
