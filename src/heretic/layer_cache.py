# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stable, non-overlapping weight caches for repeated full decoder scans."""

from __future__ import annotations

import ctypes
import math
import time
from typing import TYPE_CHECKING

import torch

from .config import LayerWeightCacheSettings
from .bf16_codec import Packed, pack_host
from .memory_tiers import try_buffer
from .system import empty_cache
from .tui_bridge import send
from .utils import print

if TYPE_CHECKING:
    from .layer_stream import Entry
    from .qwen4_experts import ExpertRow

MIB = 2**20
GIB = 2**30


class _MemoryStatus(ctypes.Structure):
    # MEMORYSTATUSEX. Windows can run out of commit before physical memory.
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _host_memory() -> _MemoryStatus:
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status


def _room(total: int, free: int, percent: int | float) -> int:
    # Signed headroom lets us evict cached tensors if another app grows.
    return int(total * percent // 100) - (total - free)


class CapacityLimit(MemoryError):
    """A predicted budget or slot limit, before an actual allocation failure."""


def is_oom(error):
    if isinstance(error, CapacityLimit):
        return False
    if isinstance(error, (MemoryError, torch.cuda.OutOfMemoryError)):
        return True
    if isinstance(error, OSError):
        return getattr(error, "winerror", None) in (8, 14, 1455)
    text = str(error).lower()
    return isinstance(error, RuntimeError) and any(s in text for s in (
        "out of memory", "defaultcpuallocator: not enough memory",
        "defaultcpuallocator: can't allocate memory", "cuda_error_out_of_memory",
    ))


class LayerWeightCache:
    """Only immutable checkpoint tensors enter these maps. Never cache a LoRA."""

    block_reserve = 0
    placement_epoch = 0
    release_trial_buffers = None

    def __init__(self, device: torch.device, buffer: bytearray, config: LayerWeightCacheSettings,
                 *, qwen4: bool = False):
        self.device = device
        self.buffer = buffer
        self.config = config
        self.qwen4 = qwen4
        self.safe_mode = False
        self.gpu: dict[tuple[Entry | ExpertRow, torch.dtype], torch.Tensor] = {}
        self.ram: dict[tuple[Entry | ExpertRow, torch.dtype], torch.Tensor | Packed] = {}
        self.uses: dict[tuple[Entry, torch.dtype], int] = {}
        self.file_bytes = 0
        self._last_check = 0.0
        host = _host_memory()
        _, total = torch.cuda.mem_get_info(self.device)
        print(f"* Memory targets: VRAM {config.vram_target_percent}% "
              f"({total * config.vram_target_percent / 100 / GIB:.2f}/{total/GIB:.2f} GiB), "
              f"RAM {config.ram_target_percent}% "
              f"({host.ullTotalPhys * config.ram_target_percent / 100 / GIB:.2f}/{host.ullTotalPhys/GIB:.2f} GiB)")

    def vram_room(self):
        free, total = torch.cuda.mem_get_info(self.device)
        return _room(total, free, self.config.vram_target_percent)

    def ram_room(self):
        host = _host_memory()
        physical = _room(host.ullTotalPhys, host.ullAvailPhys, self.config.ram_target_percent)
        return min(physical, host.ullAvailPageFile)

    def spare_vram(self, *, reserved=0, activations=0, for_weights=False):
        """Optional caches must not crowd out pending llama.cpp or decoder work."""
        if self.device.type != "cuda":
            return 0
        guard = (8 if self.safe_mode else 4) * GIB
        if for_weights and self.block_reserve and not self.safe_mode:
            # Paged Qwen4 experts are replaceable. Keep the larger guard for
            # activation storage, where a long-lived allocation is required.
            guard = self.block_reserve
        room = self.vram_room() - reserved - guard
        limit = self.config.vram_limit_mib
        if limit is not None:
            weights = sum(t.nbytes for t in self.gpu.values())
            room = min(room, limit*MIB - weights - activations)
        return max(0, room)

    def recover(self, stage):
        """Call outside the exception handler, once failed tensor references unwind."""
        release = getattr(self, "release_trial_buffers", None)
        if release is not None:
            release()
        lowering = not self.safe_mode
        if lowering:
            cfg = self.config
            floor = min(cfg.vram_target_percent, cfg.oom_target_percent)
            # Only the Qwen4 BF16 worker has replaceable routed expert pages.
            # Keep their NVML budget and bounded promotions until the last step.
            steps = (95, 90) if self.qwen4 else ()
            gpu = next((p for p in steps if floor < p < cfg.vram_target_percent), floor)
            self.safe_mode = gpu == floor
            ram = min(cfg.ram_target_percent, cfg.oom_target_percent)
            self.config = cfg.model_copy(update={"vram_target_percent": gpu, "ram_target_percent": ram})
            send("safe", gpu=gpu, ram=ram)
            print(f"[bold yellow]* OOM 안전 모드  ·  {stage}  ·  "
                  f"VRAM {cfg.vram_target_percent}% → {gpu}% / RAM {ram}%[/]")
        empty_cache()
        # Only evict an additional GiB once the last fallback has been tried.
        extra = 0 if lowering else GIB
        v = self._trim(self.gpu, max(-self.vram_room(), extra))
        self.placement_epoch += 1
        r = self._trim(self.ram, max(-self.ram_room(), extra))
        empty_cache()
        print(f"* {stage}  ·  캐시 해제  VRAM {v/GIB:.2f} GiB / RAM {r/GIB:.2f} GiB")
        return lowering or bool(v or r)

    @torch.no_grad()
    def populate(self, groups):
        # First use wins. In particular the embedding is also the tied LM head.
        # Preserve this order rather than letting every pass evict the next pass.
        for group in groups:
            for _, _, placeholder, entry in group.weights:
                key = (entry, placeholder.dtype)
                self.uses[key] = self.uses.get(key, 0) + 1
        cfg = self.config
        self._fill(self.gpu, self.device, lambda: self.vram_room() - self.block_reserve, cfg.vram_limit_mib)
        # GPU allocation itself can consume Windows commit. Measure RAM afterwards.
        self._fill(self.ram, torch.device("cpu"), self.ram_room, cfg.ram_limit_mib)
        self.report()

    def _fill(self, tier, target, available, limit_mib):
        gpu = target.type == "cuda"
        label = "VRAM" if gpu else "RAM"

        budget = max(0, available())
        if limit_mib is not None:
            budget = min(budget, limit_mib * MIB)
        print(f"* {label} weight cache budget {budget / GIB:.2f} GiB")
        if not budget:
            return
        filled = 0
        next_check = 512 * MIB
        last_report = time.monotonic()
        for key in self.uses:
            if key in self.gpu or key in self.ram:
                continue
            entry, dtype = key
            size = math.prod(entry.shape) * dtype.itemsize
            if filled >= next_check or size > 512 * MIB:
                # Account for other applications and allocator granularity.
                budget = min(budget, filled + available())
                next_check = filled + 512 * MIB
            if filled + size > budget:
                continue
            try:
                weight = entry.load(target, dtype, self.buffer)
                # Keep hot device pages and tied embeddings immediately usable.
                # The raw page and its encoding coexist briefly during admission.
                if (not gpu and not self.safe_mode and self.device.type == "cuda"
                        and self.uses[key] == 1 and dtype == torch.bfloat16
                        and entry.dtype == "BF16" and len(entry.shape) == 2
                        and 65536 <= size <= 512*MIB and size <= available()):
                    weight = pack_host(weight)
                tier[key] = weight
                del weight
            except (MemoryError, RuntimeError, OSError) as exc:
                if not is_oom(exc):
                    raise
                break
            filled += tier[key].nbytes
            now = time.monotonic()
            if now - last_report >= 15:
                print(f"* Loading {label} weight cache {filled / GIB:.2f} / {budget / GIB:.2f} GiB")
                last_report = now
        else:
            return
        # An allocation failed. The exception traceback is gone at this point.
        self.recover(f"{label} 캐시 적재")
        print(f"[yellow]* Reduced {label} weight cache after an allocation failure.[/]")

    def get(self, entry: Entry, dtype: torch.dtype) -> torch.Tensor:
        key = (entry, dtype)
        if key in self.gpu:
            return self.gpu[key]
        if key in self.ram:
            # Copy on the compute stream. Only the active block needs a
            # transient device copy. The host tensor stays immutable.
            return self.ram[key].to(self.device, non_blocking=True)
        self.file_bytes += entry.length
        return entry.load(self.device, dtype, self.buffer)

    @staticmethod
    def _trim(tier, amount):
        # Evict from the end to keep the shared embedding as long as possible.
        freed = 0
        while tier and freed < amount:
            _, value = tier.popitem()
            freed += value.nbytes
        return freed

    def _relieve_host(self, deficit, reserved):
        """Move immutable weights to spare VRAM before dropping cached copies."""
        room = self.spare_vram(reserved=reserved, for_weights=True)
        moved = 0
        for key in tuple(reversed(self.ram)):
            if moved >= deficit or not room:
                break
            size = self.ram[key].nbytes
            device_size = getattr(self.ram[key], "raw_nbytes", size)
            if device_size > room:
                continue
            value = try_buffer(lambda: self.ram[key].to(self.device))
            if value is None:
                break
            self.gpu[key] = value
            del self.ram[key]
            moved += size
            room = min(room-device_size, self.spare_vram(reserved=reserved, for_weights=True))
        dropped = self._trim(self.ram, max(0, deficit-moved))
        if moved:
            self.placement_epoch += 1
        print(f"* RAM pressure · BF16 to VRAM {moved/GIB:.2f} GiB · "
              f"evicted {dropped/GIB:.2f} GiB")

    def reserve_host(self, weight_bytes: int, *, reserved=0):
        """Make space for llama.cpp CPU layers before it allocates its buffers."""
        deficit = weight_bytes - self.ram_room()
        while deficit > 0 and self.ram:
            self._relieve_host(deficit, reserved)
            empty_cache()
            deficit = weight_bytes - self.ram_room()
        if deficit > 0:
            raise CapacityLimit("Insufficient RAM within the configured memory target.")

    def check_host_pressure(self):
        now = time.monotonic()
        if not self.ram or now - self._last_check < 10:
            return
        self._last_check = now
        room = self.ram_room()
        if room < 0:
            self._relieve_host(-room, 0)
            self.report()

    def reduce_vram(self):
        """Called outside the failed forward/optimization and its exception scope."""
        self.placement_epoch += 1
        # If RAM can hold the displaced entries, keep them off the disk path.
        # A system with a full RAM cache must still be able to release VRAM.
        cfg = self.config
        room = self.ram_room()
        if cfg.ram_limit_mib is not None:
            room = min(room, cfg.ram_limit_mib * MIB - sum(t.nbytes for t in self.ram.values()))
        freed = 0
        allocation_failed = False
        while self.gpu and freed < 2 * GIB:
            key, weight = self.gpu.popitem()
            freed += weight.nbytes
            if weight.nbytes <= room:
                try:
                    self.ram[key] = weight.cpu()
                    room -= weight.nbytes
                except (MemoryError, RuntimeError, OSError) as exc:
                    if not is_oom(exc):
                        raise
                    allocation_failed = True
                    room = 0
            del weight
        if allocation_failed:
            self.recover("CPU 오프로딩")
        empty_cache()
        print(f"* CUDA memory pressure. Released {freed / GIB:.2f} GiB of cached weights.")
        self.report()

    def report(self):
        gpu = sum(t.nbytes for t in self.gpu.values())
        ram = sum(t.nbytes for t in self.ram.values())
        saved = sum(t.raw_nbytes-t.nbytes for t in self.ram.values() if isinstance(t, Packed))
        if saved:
            print(f"* BF16 · RAM saved {saved / GIB:.2f} GiB · immutable weights")
        file_bytes = sum(
            key[0].length * uses for key, uses in self.uses.items()
            if key not in self.gpu and key not in self.ram
        )
        label = "fixed reads per pass (routed experts extra)" if self.block_reserve else "file reads per full decoder pass"
        print(f"* Weight cache: VRAM {gpu / GIB:.2f} GiB, RAM {ram / GIB:.2f} GiB, "
              f"{label} {file_bytes / GIB:.3f} GiB")

    def clear(self):
        self.placement_epoch += 1
        self.gpu.clear()
        self.ram.clear()
        empty_cache()
