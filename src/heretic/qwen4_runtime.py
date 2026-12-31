# SPDX-License-Identifier: AGPL-3.0-or-later
"""Select the Qwen4-only dependency overlay before importing the ML stack."""

import json
import sys
from pathlib import Path


def is_qwen4(path):
    config = Path(path) / "config.json"
    return config.is_file() and json.loads(config.read_bytes()).get("model_type") == "qwen4_moe"


def display_cache_policy(policy, model):
    """Mirror the layer-stream worker's per-model override without importing torch."""
    override = policy.get("qwen4_vram_target_percent")
    try:
        if override is not None and is_qwen4(model):
            return {**policy, "vram_target_percent": override}
    except (OSError, ValueError):
        # The TUI can start before a model has finished downloading.
        pass
    return policy


def activate(directory=None):
    root = Path(__file__).resolve().parents[2]
    args = sys.argv[1:]
    model = directory if directory is not None else root / "models"
    if directory is None and "--model" in args and args.index("--model") + 1 < len(args):
        model = Path(args[args.index("--model") + 1])
    if not is_qwen4(model):
        return
    overlay = root / ".venv" / "qwen4-bf16"
    if (overlay / "transformers" / "models" / "qwen4_moe").is_dir():
        sys.path.insert(0, str(overlay))


def require_bf16(settings):
    if is_qwen4(settings.model) and settings.trial_format not in ("BF16", None):
        raise ValueError("Qwen4 MoE 레이어 탐색은 BF16 원본을 선택하세요. 양자화된 Trial은 지원하지 않습니다.")
