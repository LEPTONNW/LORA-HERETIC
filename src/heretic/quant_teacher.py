# SPDX-License-Identifier: AGPL-3.0-or-later
"""Job-local RCO teacher. Save complete BF16 logits before FP32 log_softmax."""
from __future__ import annotations

import hashlib
import json
import os
import shutil

import torch


def required_bytes(job, vocabulary):
    info = job.state["kl_calibration"]
    from .quant_calibration import kl_schedule
    from .quant_kl import STEPS
    stride = kl_schedule(info, STEPS)["position_stride"]
    return (info["tokens"] // stride) * vocabulary * 2


class TeacherCache:
    """One fixed extent per scheduled batch. The optimizer commit seals its digest."""

    def __init__(self, job, schedule, vocabulary):
        self.job = job
        self.path = job.path("scale-teacher.bin")
        self.vocab = int(vocabulary)
        state = job.state
        info = state["kl_calibration"]
        identity = state["identity"]
        if (schedule["sha256"] != info["sha256"] or info["tokens_per_window"] % schedule["position_stride"]
                or state["scale_kl_recipe"] != "ggml-scale-v1"):
            raise ValueError("Incompatible teacher schedule")
        key = [state["scale_kl_recipe"], identity["signature"], identity["tokenizer"],
               self.vocab, info["tokens_per_window"], schedule]
        self.signature = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        saved = state.setdefault("scale_teacher", dict(signature=self.signature, digests={}))
        if saved["signature"] != self.signature:
            raise ValueError("Scale KL source or calibration changed")
        self.digests = saved["digests"]
        self.rows = info["tokens_per_window"] // schedule["position_stride"]
        self.batches = {}
        offset = 0
        for step, indices in enumerate(schedule["batches"]):
            size = len(indices)*self.rows*self.vocab*2
            self.batches[tuple(indices)] = (str(step), offset, size)
            offset += size
        if len(self.batches) != len(schedule["batches"]) or offset != info["tokens"]//schedule["position_stride"]*self.vocab*2:
            raise ValueError("Incomplete scale KL cache layout")
        self.size = offset

    def writer(self, indices):
        extent = self.batches.get(tuple(indices))
        if extent is None:  # RCO also evaluates a separate comparison batch.
            return None
        key, offset, size = extent

        def write(logits):
            if logits.dtype != torch.float32 or logits.shape != (len(indices)*self.rows, self.vocab):
                raise ValueError("Teacher vocabulary or KL mask changed")
            # The capped BF16 head result was widened by _logits. Refuse to
            # round if a future model computes higher precision scores.
            if torch.count_nonzero(logits.view(torch.int16)[:, ::2]):
                raise ValueError("Expected exact BF16 scores before KL normalization")
            data = logits.to(dtype=torch.bfloat16).cpu().contiguous()
            raw = memoryview(data.view(torch.uint8).numpy()).cast("B")
            path = self.job.path(self.path.name)
            with path.open("r+b" if path.exists() else "x+b") as f:
                additional = max(0, offset + size - os.fstat(f.fileno()).st_size)
                if shutil.disk_usage(path.parent).free < additional + 256*2**20:
                    raise OSError("KL 기준 분포 저장 공간 부족. 공간 확보 후 재개하세요.")
                f.seek(offset)
                if f.write(raw) != size:
                    raise OSError("Incomplete RCO teacher write")
                f.flush()
                os.fsync(f.fileno())
            self.digests[key] = hashlib.sha256(raw).hexdigest()
            print(f"RCO · KL teacher cached {int(key)+1}/{len(self.batches)} · {len(data):,} positions",
                  flush=True)
        return write

    def read(self, indices):
        key, offset, size = self.batches[tuple(indices)]
        path = self.job.path(self.path.name)
        if key not in self.digests or not path.is_file() or path.stat().st_size < offset+size:
            return None
        data = torch.empty((len(indices)*self.rows, self.vocab), dtype=torch.bfloat16)
        raw = memoryview(data.view(torch.uint8).numpy()).cast("B")
        with path.open("rb") as f:
            f.seek(offset)
            if f.readinto(raw) != size or hashlib.sha256(raw).hexdigest() != self.digests[key]:
                return None
        return data
