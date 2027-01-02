# SPDX-License-Identifier: AGPL-3.0-or-later
"""NVFP4 activation policy for saved GGUF models. KV precision is independent."""
from __future__ import annotations

GGUF_MODE_KEY = "heretic.nvfp4_mode"
ACTIVATIONS = {"W4A4": "fp4", "W4A8": "q8", "W4A16": "bf16"}
MODES = {v: k for k, v in ACTIVATIONS.items()}
REFINE_OUTPUTS = ("both", "safetensors", "gguf")


def validate(profile, mode):
    if mode is not None and (profile != "NVFP4" or not isinstance(mode, str) or mode not in ACTIVATIONS):
        raise ValueError("--nvfp4-mode W4A4 | W4A8 | W4A16 requires NVFP4")
    return mode


def bind_mode(job, mode):
    """Keep pre-selector checkpoints byte-compatible, including their old GGUF header."""
    if job is None:
        return
    if ("identity" in job.state or "nvfp4_mode" in job.state) and job.state.get("nvfp4_mode") != mode:
        raise ValueError("NVFP4 입력 정밀도가 체크포인트와 다릅니다.")
    if mode is not None:
        job.state["nvfp4_mode"] = mode


def write_mode(writer, mode, matrices=()):
    if mode is not None:
        writer.add_string(GGUF_MODE_KEY, validate("NVFP4", mode))
        # Stock GGML supports disabling A4 per tensor. Keep the Heretic
        # key as well, since that flag alone cannot request BF16.
        if mode != "W4A4" and matrices:
            names = sorted(matrices)
            if names:
                writer.add_tensor_extra_prec_a4(names, [False] * len(names))
