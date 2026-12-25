# SPDX-License-Identifier: AGPL-3.0-or-later
"""Route with the original Qwen4 gate, then fetch only the selected BF16 rows."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import finalize

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .layer_cache import MIB
from .memory_tiers import try_buffer
from .utils import print

if TYPE_CHECKING:
    from .layer_stream import Entry


@dataclass(frozen=True)
class ExpertRow:
    gate_up: "Entry"
    down: "Entry"
    index: int


class _ExpertTransfers:
    """Two pinned host pages shared by all decoder layers, one copy ahead."""

    def __init__(self, device, size):
        self.device = device
        self.host = torch.empty((2, size), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        self.stream = torch.cuda.Stream(device=device)
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.reusable = [torch.cuda.Event() for _ in range(2)]
        self.slot = 0

    def acquire(self, size):
        # The CPU must not modify a pinned source while DMA is reading it.
        done = self.ready[self.slot]
        if not done.query():
            done.synchronize()
        return self.host[self.slot, :size]

    def submit(self, source, dest, compute):
        slot = self.slot
        self.slot ^= 1
        if dest is None:
            dest = torch.empty_like(source, device=self.device)
        # Both freshly allocated storage and evicted pages may have earlier
        # compute-stream uses. Fork before submitting the preceding expert.
        self.reusable[slot].record(compute)
        self.stream.wait_event(self.reusable[slot])
        with torch.cuda.stream(self.stream), torch.inference_mode():
            dest.copy_(source, non_blocking=True)
            self.ready[slot].record(self.stream)
        return dest, self.ready[slot]


class ExpertPool:
    """Use the existing cache tiers so host pressure, OOM recovery and clear still apply."""

    GROW_INTERVAL = 8
    GROW_STEP = 256 * MIB

    def __init__(self, cache):
        self.cache = cache
        self.gpu_slots = self.ram_slots = 0
        self._layers = self._extra = self._page_bytes = self._capacity = 0
        self._headroom = []
        self._limits = None
        self._priority = {}
        self._reassigned = 0
        self._groups = []
        self._misses = Counter()
        self._spare = 0
        self._sensor = None
        self._overhead = 0
        self._growth_left = None
        self.transfers = None
        self.reset_stats()

    def reset_stats(self):
        self.active = self.possible = self.on_gpu = self.on_host = self.from_file = 0
        self.transfer_bytes = self.async_pages = 0

    def _budget(self):
        """Return signed room and admission guard for disposable expert rows."""
        cache = self.cache
        if self._sensor is not None and not cache.safe_mode and self._growth_left is not None:
            reading = self._sensor.read_vram()
            if reading is not None:
                used, total = reading
                # WDDM reports less free CUDA memory than unused board memory.
                # Charge new allocator segments even if NVML lags or residency stalls.
                charged = max(used, torch.cuda.memory_reserved(cache.device) + self._overhead)
                target = min(int(total * cache.config.vram_target_percent / 100),
                             total - cache.block_reserve)
                # The physical margin already covers one streaming block. Leave
                # space inside the target for allocator segment rounding as well.
                return target - charged, 24 * MIB
        return cache.vram_room(), cache.block_reserve

    def begin_pass(self, completed):
        self.reset_stats()
        cache = self.cache
        # Leave first prefill on the conservative CUDA path. Once its workspace
        # exists, admit bounded increments of useful BF16 rows on subsequent hits.
        self._growth_left = self.GROW_STEP if completed and self._sensor is not None else None
        room, guard = self._budget()
        # CUDA's free counter excludes allocator blocks left over from prefill
        # and KL. Return idle blocks before considering live expert eviction.
        if room < 0 or (self._sensor is None and room < guard and completed % 16 == 0):
            idle = torch.cuda.memory_reserved(cache.device) - torch.cuda.memory_allocated(cache.device)
            if idle >= 512 * MIB or (room < 0 and idle > 0):
                torch.cuda.empty_cache()
                room, guard = self._budget()
        if room < 0:
            # An external workload may have grown. Evict only immutable expert
            # rows and leave loaded attention, shared experts and adapters alone.
            released = 0
            for key in reversed(tuple(cache.gpu)):
                if isinstance(key[0], ExpertRow):
                    released += cache.gpu.pop(key).nbytes
                    if released >= cache.block_reserve - room:
                        break
            if released:
                torch.cuda.empty_cache()
                if self._layers:
                    self._set_slots(self._resident_pages())
                print(f"* Qwen4 VRAM pressure · released {released / MIB:.0f} MiB of expert cache")
        self._spare = room - guard
        if not self._layers or cache.safe_mode or self._spare <= 0:
            self._headroom.clear()
            self._misses.clear()
            return
        # Use the low-water mark, not the brief free space between batches.
        # Count driver-free bytes only. Allocator slack may still be in use.
        self._headroom.append(self._spare)
        interval = 4 if self._sensor is not None else self.GROW_INTERVAL
        if len(self._headroom) >= interval:
            spare = min(self._headroom)
            self._headroom.clear()
            self._grow(spare)
            self._misses.clear()

    def _resident_pages(self):
        return sum(isinstance(key[0], ExpertRow) for key in self.cache.gpu)

    def _set_slots(self, total):
        self._limits = None
        self._priority.clear()
        self._reassigned = 0
        self.gpu_slots, self._extra = divmod(min(total, self._capacity), self._layers)

    @property
    def quota(self):
        return self.gpu_slots * self._layers + self._extra

    def slots_for(self, layer):
        if self._limits is not None:
            return self._limits[layer]
        return self.gpu_slots + (layer < self._extra)

    def _redistribute(self, pages):
        """Lend unused per-layer slots to experts actually missing from VRAM."""
        if not self._misses or not all(self._groups):
            return
        gpu = self.cache.gpu
        limits = [sum(key in gpu for key in group) for group in self._groups]
        resident = sum(limits)
        # Count each absent expert once, preferring repeated transfers. Startup
        # quotas are ceilings, not allocations. Preserve every resident row.
        available = min(pages, self.GROW_STEP // self._page_bytes, self._capacity - resident)
        if available <= 0:
            return
        added = 0
        priority = {}
        for (layer, idx), _ in self._misses.most_common():
            if self._groups[layer][idx] in gpu:
                continue
            priority.setdefault(layer, []).append(idx)
            limits[layer] += 1
            added += 1
            if added == available:
                break
        if added:
            self._set_slots(resident + added)
            self._limits = limits
            self._priority = priority
            self._reassigned = added

    def _grow(self, spare):
        # Size the quota from *resident* rows. Do not allocate the same free
        # bytes twice when previous promotions have not been requested yet.
        current = self.quota
        if spare < self._page_bytes:
            return
        limit = self.cache.config.vram_limit_mib
        if limit is not None:
            used = sum(t.nbytes for t in self.cache.gpu.values())
            spare = min(spare, limit * MIB - used)
        pages = spare // self._page_bytes
        if pages <= 0:
            return
        resident = self._resident_pages()
        if self._limits is not None or resident < current:
            # A layer with unused slots cannot help a busy layer by increasing
            # the global ceiling. Rebuild the limits from actual occupancy.
            self._redistribute(pages)
            return
        target = min(self._capacity, resident + pages, current + self.GROW_STEP // self._page_bytes)
        if target > current:
            self._set_slots(target)
            print(f"* Qwen4 GPU expert quota +{target - current} pages · {target} total · "
                  f"VRAM target {self.cache.config.vram_target_percent}%")

    def room(self, gpu, *, temporary=False):
        cache = self.cache
        pinned = 0
        if gpu:
            if temporary:
                # KL and calibration use different, long-lived workspaces.
                available = cache.vram_room() - cache.block_reserve
            else:
                room, guard = self._budget()
                available = room - guard
                if self._growth_left is not None:
                    available = min(available, self._growth_left)
            limit = cache.config.vram_limit_mib
            tier = cache.gpu
        else:
            available = cache.ram_room() - 256 * MIB
            limit = cache.config.ram_limit_mib
            if self.transfers is not None:
                pinned = self.transfers.host.nbytes
            tier = cache.ram
        if limit is not None:
            available = min(available, limit * MIB - pinned - sum(t.nbytes for t in tier.values()))
        return max(0, available)

    def configure(self, modules):
        # Leave space for dense weights and scratch first. Spread the remainder
        # across layers instead of making the last layers read only from disk.
        count = modules[0].num_experts
        self._layers = len(modules)
        self._capacity = count * self._layers
        self._page_bytes = max(m.page_bytes for m in modules)
        self._extra = 0
        self._headroom.clear()
        self._misses.clear()
        self._groups = [getattr(module, "pages", ()) for module in modules]
        if (self.cache.device.type == "cuda" and self._sensor is None
                and self.cache.config.qwen4_vram_target_percent is not None):
            from .tui_status import Hardware

            sensor = Hardware()
            reading = sensor.read_vram()
            if reading is not None:
                used, total = reading
                self._sensor = sensor
                finalize(self, sensor.close)
                self._overhead = max(0, used - torch.cuda.memory_reserved(self.cache.device))
                percent = self.cache.config.vram_target_percent
                print(f"* Qwen4 expert cache · NVML board target {percent}% "
                      f"({total * percent / 100 / 2**30:.2f}/{total / 2**30:.2f} GiB)")
            else:
                sensor.close()
                print("* Qwen4 board telemetry unavailable · using CUDA memory limits")
        for index, module in enumerate(modules):
            module.cache_index = index
        size = max(m.size for m in modules)
        if (self.cache.device.type == "cuda" and not self.cache.safe_mode
                and self.room(False) >= 2 * self._page_bytes):
            self.transfers = try_buffer(lambda: _ExpertTransfers(self.cache.device, size))
        if self.transfers is not None:
            print(f"* Qwen4 CUDA H2D stream · 2 × {size * 2 / MIB:.2f} MiB pinned RAM")
        else:
            print("* Qwen4 H2D on compute stream (pinned buffers unavailable or disabled)")
        self._set_slots(self.room(True) // self._page_bytes)
        self.ram_slots = min(count - self.gpu_slots, self.room(False) // sum(m.page_bytes for m in modules))
        print(f"* Qwen4 BF16 routed experts on demand · {count}/layer · "
              f"GPU quota {self.quota} pages · RAM up to {self.ram_slots}/layer")

    def report(self):
        resident = sum(t.nbytes for k, t in self.cache.gpu.items() if isinstance(k[0], ExpertRow))
        reading = self._sensor.read_vram() if self._sensor is not None else None
        if reading is not None:
            used, total = reading
            memory = f"board VRAM {used / 2**30:.1f}/{total / 2**30:.1f}G"
        else:
            memory = f"CUDA room after reserve {self._spare / MIB:.0f} MiB"
        return (f"routed experts {self.active}/{self.possible} · VRAM {self.on_gpu} "
                f"RAM {self.on_host} file {self.from_file} · "
                f"expert transfers {self.transfer_bytes / MIB:.1f} MiB · async H2D {self.async_pages} · "
                f"GPU expert cache {resident / 2**30:.2f} GiB "
                f"({self._resident_pages()}/{self.quota} pages) · "
                f"{memory} · "
                f"last reassignment {self._reassigned} slots")


def _read_row(files, stack, entry, index, target):
    handle = files.get(entry.file)
    if handle is None:
        handle = files[entry.file] = stack.enter_context(entry.reader())
    handle.seek(entry.offset + index * len(target))
    while target:
        n = handle.readinto(target)
        if not n:
            raise EOFError(f"Truncated Qwen4 expert {index} in {entry.file}")
        target = target[n:]


class PagedExperts(nn.Module):
    """Exact eager expert math, with a page for each gate/up and down pair."""

    def __init__(self, original, entries, prefix, pool):
        super().__init__()
        self.pool = pool
        self.cache_index = 0
        self.act_fn = original.act_fn
        self.keys = (prefix + ".gate_up_proj", prefix + ".down_proj")
        self.shapes = (tuple(original.gate_up_proj.shape), tuple(original.down_proj.shape))
        self.num_experts, twice_mid, width = self.shapes[0]
        if self.shapes[1] != (self.num_experts, width, twice_mid // 2) or twice_mid % 2:
            raise ValueError("Unexpected Qwen4 packed expert dimensions.")
        self.up_size = twice_mid * width
        self.size = self.up_size + width * (twice_mid // 2)
        self.page_bytes = 2 * self.size
        self.local = None
        self.bind(entries)

    def bind(self, entries):
        if self.local is not None:
            raise RuntimeError("Cannot rebind active Qwen4 experts.")
        up, down = (entries[k] for k in self.keys)
        if ((up.shape, down.shape) != self.shapes or up.dtype != "BF16" or down.dtype != "BF16"
                or up.length != self.num_experts * self.up_size * 2
                or down.length != self.num_experts * (self.size - self.up_size) * 2):
            raise ValueError(f"Invalid Qwen4 BF16 expert storage for {self.keys[0]}")
        cache = self.pool.cache
        for key in getattr(self, "pages", ()):
            cache.gpu.pop(key, None)
            cache.ram.pop(key, None)
        self.pages = [(ExpertRow(up, down, i), torch.bfloat16) for i in range(self.num_experts)]
        if self.pool._groups:
            self.pool._groups[self.cache_index] = self.pages
            self.pool._priority.pop(self.cache_index, None)
            self.pool._misses.clear()
            self.pool._headroom.clear()
        self.frequency = np.zeros(self.num_experts, dtype=np.float64)
        self.tier = np.zeros(self.num_experts, dtype=np.int8)
        self.cold = []
        self.calls = 0
        self._ranked_slots = None

    def _rank(self, active):
        # Popularity only affects placement. Neither the route nor a computed
        # activation is cached. Hysteresis limits churn between successive batches.
        self.frequency[active] += 1
        self.calls += 1
        pool = self.pool
        slots = pool.slots_for(self.cache_index)
        priority = pool._priority.pop(self.cache_index, None)
        scheduled = self.calls % 32 == 1
        if not scheduled and slots == self._ranked_slots and not priority:
            return
        self._ranked_slots = slots
        order = np.argsort(-(self.frequency + self.tier * 2), kind="stable")
        if priority:
            # Old rank bonuses can otherwise leave the new slots assigned to
            # dormant experts. Keep resident rows and promote on the next hit.
            keep = np.array([key in pool.cache.gpu for key in self.pages])
            keep[priority] = True
            order = np.concatenate((order[keep[order]], order[~keep[order]]))
        if scheduled:
            self.frequency *= 0.5
        self.tier.fill(0)
        self.tier[order[:slots + pool.ram_slots]] = 1
        self.tier[order[:slots]] = 2
        # Keep resident rows usable until a new hot expert really needs their
        # slot. Releasing them all on every rerank fragments the CUDA allocator.
        self.cold = [self.pages[i] for i in order[slots:] if self.pages[i] in pool.cache.gpu]
        for idx, key in enumerate(self.pages):
            if self.tier[idx] == 0:
                pool.cache.ram.pop(key, None)

    @contextmanager
    def reuse(self):
        # KL and calibration walk all microbatches of a layer in one lease.
        # Reuse only the union of rows actually requested in this lease.
        self.local = {}
        try:
            yield
        finally:
            self.local = None

    def _fetch(self, active, files, stack):
        pool = self.pool
        cache = pool.cache
        transfers = None if cache.safe_mode else pool.transfers
        compute = torch.cuda.current_stream(cache.device) if transfers is not None else None
        pages = self._load(active, files, stack, transfers, compute)
        if transfers is None:
            for page, _ in pages:
                yield page
            return
        # Join any outstanding copy even if a read or a kernel raises before
        # its consumer is queued. Destinations belong to the compute stream.
        stack.callback(compute.wait_stream, transfers.stream)
        pending = next(pages)
        for following in pages:
            page, ready = pending
            pending = following
            if ready is not None:
                compute.wait_event(ready)
            yield page
        page, ready = pending
        if ready is not None:
            compute.wait_event(ready)
        yield page

    def _load(self, active, files, stack, transfers, compute):
        pool = self.pool
        cache = pool.cache
        # Check dynamic room only on demand, at most once per tier per layer.
        gpu_room = host_room = None
        for position, idx in enumerate(active):
            key = self.pages[idx]
            page = cache.gpu.get(key)
            if page is None and self.local is not None:
                page = self.local.get(idx)
            if page is not None:
                pool.on_gpu += 1
                yield page, None
                continue
            if self.local is None and pool._headroom:
                pool._misses[self.cache_index, idx] += 1
            tier = self.tier[idx] if not cache.safe_mode else 0
            victim = None
            if tier == 2:
                while self.cold:
                    candidate = self.cold.pop()
                    # With lookahead the previous page has not run yet.
                    # Defer this promotion rather than overwrite its weights.
                    if transfers is not None and position and candidate is self.pages[active[position - 1]]:
                        self.cold.append(candidate)
                        tier = 1
                        break
                    if candidate in cache.gpu:
                        victim = candidate
                        break
            if victim is None and (tier == 2 or self.local is not None):
                if gpu_room is None:
                    gpu_room = pool.room(True, temporary=self.local is not None)
                    if self.local and cache.config.vram_limit_mib is not None:
                        cap = cache.config.vram_limit_mib * MIB
                        used = sum(t.nbytes for t in cache.gpu.values()) + len(self.local) * self.page_bytes
                        gpu_room = min(gpu_room, cap - used)
                if tier == 2 and gpu_room < self.page_bytes:
                    tier = 1
            host = cache.ram.get(key)
            pinned = transfers.acquire(self.size) if transfers is not None else None
            if host is None:
                row = key[0]
                if tier == 1 and host_room is None:
                    host_room = pool.room(False)
                retain = tier == 1 and host_room >= self.page_bytes
                # Read directly into the transfer buffer for transient rows.
                # A long-lived RAM cache entry always owns separate storage.
                host = (pinned if pinned is not None and not retain else
                        torch.empty(self.size, dtype=torch.bfloat16, device="cpu"))
                raw = memoryview(host.view(torch.uint8).numpy())
                _read_row(files, stack, row.gate_up, idx, raw[:2 * self.up_size])
                _read_row(files, stack, row.down, idx, raw[2 * self.up_size:])
                cache.file_bytes += self.page_bytes
                pool.from_file += 1
                if retain:
                    cache.ram[key] = host
                    host_room -= self.page_bytes
            else:
                pool.on_host += 1
            page = cache.gpu.pop(victim) if victim is not None else None
            ready = None
            if pinned is not None:
                if host is not pinned:
                    # One contiguous memcpy. Avoid starting a CPU worker team per row.
                    memoryview(pinned.view(torch.uint8).numpy())[:] = memoryview(host.view(torch.uint8).numpy())
                page, ready = transfers.submit(pinned, page, compute)
                pool.async_pages += 1
            elif page is not None:
                with torch.inference_mode():
                    page.copy_(host, non_blocking=True)
            else:
                page = host.to(cache.device, non_blocking=True)
            pool.transfer_bytes += self.page_bytes
            if tier == 2:
                cache.gpu[key] = page
                cache.ram.pop(key, None)
                if victim is None:
                    gpu_room -= self.page_bytes
                    if self.local is None and pool._growth_left is not None:
                        pool._growth_left -= self.page_bytes
            elif self.local is not None and not cache.safe_mode and gpu_room >= self.page_bytes:
                self.local[idx] = page
                gpu_room -= self.page_bytes
            yield page, ready

    def forward(self, hidden_states, top_k_index, top_k_weights):
        # Original eager order is expert ID, then top-k position, then token.
        # One CPU transfer replaces a CUDA nonzero/where sync for every expert.
        ids = top_k_index.T.contiguous().cpu().numpy().reshape(-1)
        output = torch.zeros_like(hidden_states)
        if not len(ids):
            return output
        if ids.min() < 0 or ids.max() > self.num_experts:
            raise ValueError("Invalid Qwen4 router index.")
        counts = np.bincount(ids, minlength=self.num_experts + 1)[:self.num_experts]
        active = np.flatnonzero(counts)
        if not active.size:
            return output
        self._rank(active)
        self.pool.active += len(active)
        self.pool.possible += self.num_experts
        # A sentinel equal to num_experts is sorted last and skipped as in eager.
        order = np.argsort(ids, kind="stable")[:int(counts.sum())]
        coordinates = np.stack(np.divmod(order, hidden_states.shape[0]))
        coordinates = torch.from_numpy(coordinates).to(hidden_states.device)
        start = 0
        with ExitStack() as stack:
            indices = active.tolist()
            pages = self._fetch(indices, {}, stack)
            for idx, page in zip(indices, pages, strict=True):
                end = start + int(counts[idx])
                pos, tokens = coordinates[:, start:end].unbind()
                start = end
                up = page[:self.up_size].view(self.shapes[0][1:])
                down = page[self.up_size:].view(self.shapes[1][1:])
                gate, value = F.linear(hidden_states[tokens], up).chunk(2, dim=-1)
                partial = F.linear(self.act_fn(gate) * value, down)
                partial = partial * top_k_weights[tokens, pos, None]
                output.index_add_(0, tokens, partial.to(output.dtype))
        return output


def prepare_experts(text, entries, prefix, pool):
    modules = []
    for i, layer in enumerate(text.layers):
        name = f"{prefix}.layers.{i}.mlp.experts"
        experts = PagedExperts(layer.mlp.experts, entries, name, pool)
        layer.mlp.experts = experts.eval()
        modules.append(experts)
    return modules
