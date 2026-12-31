# SPDX-License-Identifier: AGPL-3.0-or-later
"""Admission and peak telemetry for one Gemma decoder block at a time."""
from __future__ import annotations

import gc
import math
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass

import torch

MIB = 1024 ** 2


@dataclass(frozen=True)
class Budget:
    total: int
    external: int
    resident: int
    cap: int

    def allowance(self, percent):
        return max(0, min(self.cap, self.total * percent // 100 - self.external))

    def plan(self, fixed, variable, units, *, safe=False, force_split=False):
        axes = (units,) if isinstance(units, int) else units
        def room(percent):
            return self.allowance(percent) - self.resident - fixed

        if not safe and not force_split and room(95) >= variable:
            return 95, 1
        percent = 85 if safe else 90
        if room(percent) <= 0:
            return percent, None
        # Bound the largest integral shard including the last partial unit.
        needed = 2
        for count in axes:
            size = min(count, room(percent) * count // variable)
            if size < 1:
                return percent, None
            needed = max(needed, math.ceil(count / size))
        return percent, needed


def _snapshot(device):
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    cap = int(total * torch.cuda.get_per_process_memory_fraction(device))
    return Budget(total, max(0, total - free - reserved), reserved, cap)


@contextmanager
def _measure(device, budget, percent, record):
    previous = torch.cuda.get_per_process_memory_fraction(device)
    fraction = min(previous, budget.allowance(percent) / budget.total)
    done = threading.Event()
    record.update(total_bytes=budget.total, external_bytes=budget.external,
                  allocator_limit_bytes=int(fraction * budget.total), device_peak_bytes=0)
    def sample():
        while True:
            free, total = torch.cuda.mem_get_info(device)
            record["device_peak_bytes"] = max(record["device_peak_bytes"], total - free)
            if done.wait(.025):
                return

    monitor = threading.Thread(target=sample, daemon=True)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    try:
        monitor.start()
        try:
            yield
            torch.cuda.synchronize(device)
        finally:
            done.set()
            monitor.join()
            record.update(allocated_peak_bytes=torch.cuda.max_memory_allocated(device),
                          reserved_peak_bytes=torch.cuda.max_memory_reserved(device))
    finally:
        torch.cuda.set_per_process_memory_fraction(previous, device)


def run_bounded(job, sizing, device, log, *, force_split=False, safe=False, cache_bytes=0):
    """job returns CPU results only. No packed weight changes before success."""
    fixed, variable, units = sizing
    parts = 1
    while device.type == "cuda":
        torch.cuda.empty_cache()
        budget = _snapshot(device)
        streamed = bool(cache_bytes and (safe or force_split or
                        budget.resident + fixed + variable + cache_bytes > budget.allowance(95)))
        percent, required = budget.plan(fixed, variable, units, safe=safe, force_split=force_split)
        if streamed and percent == 95:
            percent = 90
            if budget.resident + fixed + variable > budget.allowance(percent):
                percent, required = budget.plan(fixed, variable, units, force_split=True)
        if required is None:
            break
        parts = max(parts, required)
        record = dict(device=str(device), limit_pct=percent, parts=parts, oom=False)
        kwargs = {}
        if streamed:
            # Keep complete logits/gradient pairs on the GPU while they fit.
            # CPU-resident alternatives and moments use a bounded transfer ring.
            free = budget.allowance(percent) - budget.resident - fixed - math.ceil(variable / parts)
            kwargs["gpu_bytes"] = max(0, free)
            record.update(streaming=True, score_budget_bytes=kwargs["gpu_bytes"])
        log.append(record)
        start = time.monotonic()
        try:
            with _measure(device, budget, percent, record):
                result = job(device, parts, **kwargs)
            return result
        except torch.cuda.OutOfMemoryError:
            record["oom"] = True
        finally:
            record["seconds"] = round(time.monotonic()-start, 3)
        # Drop the failed traceback before trying to free its tensors.
        from .bf16_cache import release as release_weights
        release_weights()
        gc.collect()
        torch.cuda.empty_cache()
        safe = True
        max_parts = units if isinstance(units, int) else max(units)
        if parts >= max_parts:
            break
        parts = min(max_parts, 2*parts)
        print(f"GSQ · CUDA OOM · 85% · retry in {parts} parts or more", flush=True)
    start = time.monotonic()
    log.append(dict(device="cpu", parts=1, oom=False))
    if device.type == "cuda":
        print("GSQ · layer workspace exceeds available VRAM · CPU", flush=True)
    result = job(torch.device("cpu"), 1)
    log[-1]["seconds"] = round(time.monotonic()-start, 3)
    return result
