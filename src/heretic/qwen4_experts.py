# SPDX-License-Identifier: AGPL-3.0-or-later
"""Route with the original Qwen4 gate, then fetch only the selected BF16 rows."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING
from weakref import finalize

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bf16_codec import DecodePipeline, Packed, cpu_view, enabled, pack_host, restore_into, transfer_bytes
from .layer_cache import MIB
from .memory_tiers import try_buffer
from .qwen4_staging import TripleTransfers, stage_packed
from .utils import print

if TYPE_CHECKING:
    from .layer_stream import Entry


@dataclass(frozen=True)
class ExpertRow:
    gate_up: "Entry"
    down: "Entry"
    index: int


def pack_page(row):
    """The caller can reuse the source slot once we own compressed bytes."""
    item = try_buffer(lambda: pack_host(row))
    return item if isinstance(item, Packed) else None


class _ExpertTransfers:
    """Bounded pinned ring shared by all decoder layers."""

    def __init__(self, device, size, slots):
        self.device = device
        self.slots = slots
        self.host = torch.empty((slots, size), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        self.stream = torch.cuda.Stream(device=device)
        self.decoder = DecodePipeline()
        self.ready = [torch.cuda.Event() for _ in range(slots)]
        self.reusable = [torch.cuda.Event() for _ in range(slots)]
        self.slot = 0

    def acquire(self, size):
        # The CPU must not modify a pinned source while DMA is reading it.
        done = self.ready[self.slot]
        if not done.query():
            done.synchronize()
        return self.host[self.slot, :size]

    def submit(self, source, dest, compute, packed=None):
        slot = self.slot
        self.slot = (slot + 1) % self.slots
        if dest is None:
            dest = torch.empty_like(source, device=self.device)
        # Both freshly allocated storage and evicted pages may have earlier
        # compute-stream uses. Fork before submitting the preceding expert.
        self.reusable[slot].record(compute)
        self.stream.wait_event(self.reusable[slot])
        with torch.cuda.stream(self.stream), torch.inference_mode():
            try:
                if packed is None:
                    dest.copy_(source, non_blocking=True)
                else:
                    restore_into(packed, dest, staged=source.view(torch.uint8)[:packed.nbytes],
                                 pipeline=self.decoder)
            finally:
                self.ready[slot].record(self.stream)
        return dest, self.ready[slot]


class ExpertPool:
    """Use the existing cache tiers so host pressure, OOM recovery and clear still apply."""

    GROW_INTERVAL = 8
    GROW_STEP = 256 * MIB
    BALANCE_INTERVAL = 16

    def __init__(self, cache):
        self.cache = cache
        self.gpu_slots = self.ram_slots = 0
        self._host_budget = self._host_samples = self._host_bytes = 0
        self.pack_ram = True
        self._layers = self._extra = self._page_bytes = self._capacity = 0
        self._headroom = []
        self._limits = None
        self._priority = {}
        self._reassigned = 0
        self._groups = []
        self._misses = Counter()
        self._loans = {}
        self._heat = None
        self._exchanges = 0
        self._balance_age = 0
        self._layer_epochs = []
        self._spare = 0
        self._sensor = None
        self._overhead = 0
        self._growth_left = None
        self.transfers = None
        self.lookups = ()
        self.dispatch = None
        self.route_edges = None
        self.schedule = None
        self.pipeline = None
        self.pair_disabled = False
        self.prefill_floor = 0
        self.residency_epoch = 0
        self.checking = False
        self.reset_stats()

    def reset_stats(self):
        self.active = self.possible = self.on_gpu = self.on_host = self.from_file = 0
        self.transfer_bytes = self.async_pages = self.packed_pages = 0
        self.native_pages = 0

    @property
    def reference_mode(self):
        return (self.checking or self.cache.safe_mode
                or (self.schedule is not None and self.schedule.disabled))

    def _budget(self):
        """Return signed room and admission guard for disposable expert rows."""
        cache = self.cache
        if self._sensor is not None and not cache.safe_mode and self._growth_left is not None:
            reading = self._sensor.read_vram()
            if reading is not None:
                used, total = reading
                # WDDM reports less free CUDA memory than unused board memory.
                # Charge new allocator segments even if NVML lags or residency stalls.
                reserved = torch.cuda.memory_reserved(cache.device)
                charged = max(used, reserved + self._overhead) + max(0, self.prefill_floor - reserved)
                target = min(int(total * cache.config.vram_target_percent / 100),
                             total - cache.block_reserve)
                # The physical margin already covers one streaming block. Leave
                # space inside the target for allocator segment rounding as well.
                return target - charged, 24 * MIB
        room = cache.vram_room()
        if self.prefill_floor:
            room -= max(0, self.prefill_floor - torch.cuda.memory_reserved(cache.device))
        return room, cache.block_reserve

    def begin_pass(self, completed, *, state_bytes=0):
        self.reset_stats()
        cache = self.cache
        # Reserve recurrent states before admitting replaceable experts on a
        # paired prefill. Reusable allocator blocks already cover part of it.
        self.prefill_floor = torch.cuda.memory_allocated(cache.device) + state_bytes if state_bytes else 0
        if self.lookups and (cache.safe_mode or (completed % 16 == 0 and cache.ram_room() < 0)):
            for lookup in self.lookups:
                lookup.reserve(0)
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
                    # The NVML target already includes a scratch margin. Do
                    # not evict another whole decoder block on every small
                    # overrun. Keep the larger reserve for the CUDA-only path.
                    if released >= guard - room:
                        break
            if released:
                torch.cuda.empty_cache()
                self.residency_epoch += 1
                if self._layers:
                    limits = [sum(k in cache.gpu for k in group) for group in self._groups]
                    self._set_slots(self._resident_pages())
                    if sum(limits) == self.quota:
                        self._limits = limits
                print(f"* Qwen4 VRAM pressure · released {released / MIB:.0f} MiB of expert cache")
                self._headroom.clear()
                self._misses.clear()
                return
        self._spare = room - guard
        if self.reference_mode:
            self._loans.clear()
        elif self._layers:
            self._balance_age += 1
            if self._balance_age >= self.BALANCE_INTERVAL:
                self._balance_age = 0
                self._balance()
                self._heat *= 0.5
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

    def has_loan(self, layer, ids):
        targets = self._loans.get(layer)
        return bool(targets and any(i in targets for i in ids))

    def _balance(self):
        """Trade equal-size pages at saturation, without guessing future routes.

        Plan only at pass boundaries. A donor remains live until the new row
        actually routes, and a stale plan can always fall back to normal I/O.
        """
        self._loans.clear()
        if (self._layers < 2 or not all(self._groups) or not self.quota
                or self.reference_mode or self._spare + self.cache.block_reserve < 0):
            return
        if self._spare >= self._page_bytes and self.room(True) >= self._page_bytes:
            return  # Normal growth has priority over evictions.
        gpu = self.cache.gpu
        live = np.fromiter((k in gpu for group in self._groups for k in group),
                           dtype=np.bool_, count=self._capacity).reshape(self._heat.shape)
        counts = live.sum(axis=1)
        # Keep a small floor on every populated layer. Only move pages if
        # multiple independent visits justify evicting the current resident.
        floor = max(1, int(counts.sum()) // (4 * self._layers))
        budgets = counts - floor
        donors = np.flatnonzero(live & (budgets[:, None] > 0))
        targets = np.flatnonzero(~live & (self._heat >= 3))
        if not donors.size or not targets.size:
            return
        heat = self._heat.ravel()
        width = self._heat.shape[1]
        limit = min(32, max(1, int(counts.sum()) // 64))
        # Intra-layer swaps are already covered by PagedExperts._rank.
        candidates = donors[np.argsort(heat[donors], kind="stable")[:4 * limit]]
        available = [int(d) for d in candidates]
        moved = 0
        for target in targets[np.argsort(-heat[targets], kind="stable")[:4 * limit]]:
            dst, idx = divmod(int(target), width)
            for d in available:
                if heat[target] < heat[d] * 1.5 + 2:
                    break
                src, old = divmod(d, width)
                if src == dst or budgets[src] <= 0:
                    continue
                self._loans.setdefault(dst, {})[idx] = (src, self._groups[src][old])
                budgets[src] -= 1
                available.remove(d)
                moved += 1
                break
            if moved >= limit:
                break
        if moved:
            # Align limits with real occupancy before moving any quota.
            self._limits = counts.tolist()
            self.gpu_slots, self._extra = divmod(int(counts.sum()), self._layers)
            self._priority.clear()

    def claim_loan(self, layer, idx, page_bytes):
        """Return a recyclable page key from a *different*, inactive layer."""
        plan = self._loans.get(layer)
        if not plan or self.reference_mode:
            return None
        pair = plan.pop(idx, None)
        if pair is None:
            return None
        source, key = pair
        page = self.cache.gpu.get(key)
        if (page is None or page.nbytes != page_bytes or self._limits is None
                or self._limits[source] <= 1 or self._limits[layer] >= len(self._groups[layer])):
            return None
        self._limits[source] -= 1
        self._limits[layer] += 1
        self._layer_epochs[source] += 1
        self._exchanges += 1
        return key

    def _set_slots(self, total):
        self._loans.clear()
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

    def _host_sample(self, size):
        # The raw page size remains mandatory for all CUDA slots. Only adjust
        # RAM quotas from observed compression, never a guessed target ratio.
        if not self._layers:
            return
        self._host_samples += 1
        self._host_bytes += size
        if self._host_samples == 1 or self._host_samples % 32 == 0:
            room = self._host_budget * self._host_samples // self._host_bytes
            self.ram_slots = min(self._capacity // self._layers - self.gpu_slots, room)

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
            pinned += sum(lookup.cache_bytes for lookup in self.lookups)
            tier = cache.ram
        if limit is not None:
            available = min(available, limit * MIB - pinned - sum(t.nbytes for t in tier.values()))
        return max(0, available)

    def configure(self, modules, lookups=(), *, batch_size=8, top_k=8):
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
        self._heat = np.zeros((self._layers, count), dtype=np.float32)
        self._layer_epochs = [0] * self._layers
        self._balance_age = 0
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
        self.lookups = tuple(lookups)
        if self.cache.device.type == "cuda" and not self.cache.safe_mode:
            from .qwen4_dispatch import dispatcher

            self.dispatch = dispatcher()
            # Do not enlarge the transient GPU window beyond the reserved block.
            budget = min(self.room(False), self.cache.block_reserve // 2)
            for slots in ((12, 6, 3, 2) if self.dispatch is not None else (8, 4, 2)):
                if budget >= slots * self._page_bytes:
                    factory = TripleTransfers if slots % 3 == 0 else _ExpertTransfers
                    self.transfers = try_buffer(lambda: factory(self.cache.device, size, slots))
                    if self.transfers is not None:
                        break
            for lookup in self.lookups:
                limit = min(16 * MIB, self.room(False) // len(self.lookups))
                if limit:
                    try_buffer(lambda: lookup.reserve(limit))
            engine = "C++ ATen" if self.dispatch is not None else "Python eager"
            ple_bytes = sum(lookup.cache_bytes for lookup in self.lookups)
            print(f"* Qwen4 stable CUDA routing · {engine} · PLE cache {ple_bytes / MIB:.1f} MiB")
            if self.dispatch is not None and self.transfers is not None:
                from .qwen4_schedule import GpuSchedule

                try:
                    self.schedule = GpuSchedule(self.cache.device, count, min(32, batch_size or 8),
                                                top_k, modules[0])
                except (RuntimeError, MemoryError) as exc:
                    print(f"* Qwen4 GPU overlap unavailable · serial BF16 ({exc})")
                if self.schedule is not None:
                    mode = "CUDA Graph" if self.schedule.plan.graph is not None else "eager"
                    lanes = "two batches, shared H2D" if self.schedule.peer is not None else "single batch"
                    print(f"* Qwen4 GPU-first · {mode} · {lanes} · bitwise check on first use")
        if self.transfers is not None:
            print(f"* Qwen4 CUDA H2D stream · {self.transfers.slots} × {size * 2 / MIB:.2f} MiB pinned RAM")
            if isinstance(self.transfers, TripleTransfers):
                print(f"* Qwen4 triple buffer · {self.transfers.workers} RAM workers · C++ page staging")
        else:
            print("* Qwen4 H2D on compute stream (pinned buffers unavailable or disabled)")
        self._set_slots(self.room(True) // self._page_bytes)
        self._host_budget = self.room(False) // self._layers
        self._host_samples = self._host_bytes = 0
        self.ram_slots = min(count - self.gpu_slots, self._host_budget // self._page_bytes)
        # Eager projection calls may have no spare cycles for decompression.
        # Keep all rows raw if they already fit and graphs aren't available.
        graph = self.schedule is not None and getattr(self.schedule, "cold", None) is not None
        self.pack_ram = graph or self.ram_slots + self.gpu_slots < count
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
        schedule = f" · {self.schedule.report()}" if self.schedule is not None else ""
        if isinstance(self.transfers, TripleTransfers):
            schedule += (f" · RAM workers {self.transfers.active_workers}"
                         f" · staged {self.transfers.staged} · file staged {self.transfers.file_staged}"
                         f" · H2D windows {self.transfers.submissions}"
                         f" · direct {self.transfers.direct_windows}")
        if self.packed_pages:
            saved = sum(t.raw_nbytes-t.nbytes for t in self.cache.ram.values() if isinstance(t, Packed))
            schedule += f" · packed {self.packed_pages} pages · BF16 RAM saved {saved / MIB:.0f} MiB"
        return (f"routed experts {self.active}/{self.possible} · VRAM {self.on_gpu} "
                f"RAM {self.on_host} file {self.from_file} · "
                f"expert payload {self.transfer_bytes / MIB:.1f} MiB · async H2D {self.async_pages} · "
                f"C++ {self.native_pages}/{self.active} · "
                f"PLE hits {sum(x.hits for x in self.lookups)}/{sum(x.requests for x in self.lookups)} · "
                f"GPU expert cache {resident / 2**30:.2f} GiB "
                f"({self._resident_pages()}/{self.quota} pages) · "
                f"{memory} · "
                f"last reassignment {self._reassigned} slots · swaps {self._exchanges}{schedule}")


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
            self.pool._loans.clear()
            self.pool._heat[self.cache_index].fill(0)
            self.pool._priority.pop(self.cache_index, None)
            self.pool._misses.clear()
            self.pool._headroom.clear()
        self.frequency = np.zeros(self.num_experts, dtype=np.float64)
        self.tier = np.zeros(self.num_experts, dtype=np.int8)
        self.cold = []
        self.calls = 0
        self._ranked_slots = None
        self.invalidate_residency()

    def invalidate_residency(self):
        self._resident = None

    def resident_mask(self):
        cache = self.pool.cache
        epoch = (self.pool.residency_epoch, getattr(cache, "placement_epoch", 0),
                 self.pool._layer_epochs[self.cache_index] if self.pool._layer_epochs else 0)
        if self._resident is None or self._resident_epoch != epoch:
            host = np.fromiter((k in cache.gpu for k in self.pages), dtype=np.bool_,
                               count=self.num_experts)
            self._resident = torch.from_numpy(host).to(cache.device, non_blocking=True)
            self._resident_epoch = epoch
        return self._resident

    def _rank(self, active):
        # Popularity only affects placement. Neither the route nor a computed
        # activation is cached. Hysteresis limits churn between successive batches.
        self.frequency[active] += 1
        self.calls += 1
        pool = self.pool
        if self.local is None and pool._heat is not None:
            pool._heat[self.cache_index, active] += 1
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

    def _fetch(self, active, files, stack, protected=(), on_staged=None):
        pool = self.pool
        cache = pool.cache
        # The first-use bitwise reference must not share the fast staging path.
        transfers = None if pool.reference_mode else pool.transfers
        if isinstance(transfers, TripleTransfers):
            yield from transfers.fetch(self, active, files, stack, protected, on_staged)
            return
        compute = torch.cuda.current_stream(cache.device) if transfers is not None else None
        busy = set(protected)
        pages = self._load(active, files, stack, transfers, compute, busy)
        if transfers is None:
            if on_staged is not None:
                on_staged()
            for page, _ in pages:
                yield [page]
                busy.clear()
                busy.update(protected)
            return
        # Join any outstanding copy even if a read or a kernel raises before
        # its consumer is queued. Destinations belong to the compute stream.
        stack.callback(compute.wait_stream, transfers.stream)
        width = transfers.slots // 2
        start = 0
        pending = list(islice(pages, width))
        # Queue independent resident work while the first DMA is in flight.
        # The consumer waits for the copied pages only at the window boundary.
        if on_staged is not None:
            on_staged()
        while pending:
            # Keep the next window in flight. One H2D stream means that waiting
            # on the last copy also covers earlier misses in this window.
            following = list(islice(pages, width))
            for _, ready in reversed(pending):
                if ready is not None:
                    compute.wait_event(ready)
                    break
            yield [page for page, _ in pending]
            end = start + len(pending)
            busy.difference_update(active[start:end])
            start = end
            pending = following

    def _load(self, active, files, stack, transfers, compute, busy, *, staged=None):
        pool = self.pool
        cache = pool.cache
        # Check dynamic room only on demand, at most once per tier per layer.
        gpu_room = host_room = None
        for idx in active:
            busy.add(idx)
            key = self.pages[idx]
            page = cache.gpu.get(key)
            if page is None and self.local is not None:
                page = self.local.get(idx)
            if page is not None:
                if self._resident is not None and self.local is None:
                    # A previously absent row may have been promoted by RAM relief.
                    self.invalidate_residency()
                pool.on_gpu += 1
                yield page, None
                continue
            if self.local is None and pool._headroom and not pool.checking:
                pool._misses[self.cache_index, idx] += 1
            tier = self.tier[idx] if not cache.safe_mode and not pool.checking else 0
            victim = (pool.claim_loan(self.cache_index, idx, self.page_bytes)
                      if self.local is None and pool._loans else None)
            if victim is not None:
                tier = 2
            elif tier == 2:
                while self.cold:
                    candidate = self.cold.pop()
                    # A hit in either prefetched window has not necessarily run.
                    if candidate[0].index in busy:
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
            copied = False
            if staged is not None:
                pinned, copied = staged.reserve(idx, host)
                pinned = pinned[:self.size]
            else:
                pinned = transfers.acquire(self.size) if transfers is not None else None
            if host is None:
                row = key[0]
                if tier == 1 and host_room is None:
                    host_room = pool.room(False)
                prepared = staged.prepacked if copied and staged is not None else {}
                packed = prepared.get(idx)
                retain = tier == 1 and host_room >= (packed.nbytes if packed is not None else self.page_bytes)
                # Read directly into the transfer buffer for transient rows.
                # A long-lived RAM cache entry always owns separate storage.
                if retain and packed is not None:
                    host = packed
                    copied = False
                else:
                    host = (pinned if pinned is not None and not retain else
                            torch.empty(self.size, dtype=torch.bfloat16, device="cpu"))
                    if not copied:
                        raw = memoryview(host.view(torch.uint8).numpy())
                        _read_row(files, stack, row.gate_up, idx, raw[:2 * self.up_size])
                        _read_row(files, stack, row.down, idx, raw[2 * self.up_size:])
                    elif host is not pinned:
                        memoryview(host.view(torch.uint8).numpy())[:] = memoryview(pinned.view(torch.uint8).numpy())
                cache.file_bytes += self.page_bytes
                pool.from_file += 1
                if retain:
                    if pool.pack_ram and enabled() and not pool.reference_mode:
                        if idx not in prepared:
                            item = pack_page(host)
                            if item is not None:
                                host = item
                                copied = False  # The file worker staged raw bytes.
                        pool._host_sample(host.nbytes)
                    cache.ram[key] = host
                    host_room -= host.nbytes
            else:
                pool.on_host += 1
            if isinstance(host, Packed) and pool.reference_mode:
                # Reference checks must be independent of the CUDA codec.
                host = cpu_view(host)
                copied = False
            packed = host if isinstance(host, Packed) else None
            page = cache.gpu.pop(victim) if victim is not None else None
            ready = None
            if pinned is not None:
                if not copied and host is not pinned:
                    if packed is not None:
                        stage_packed(pinned, packed)
                    else:
                        # One contiguous memcpy. Avoid starting a CPU worker team per row.
                        memoryview(pinned.view(torch.uint8).numpy())[:] = memoryview(host.view(torch.uint8).numpy())
                if staged is not None:
                    page = staged.enqueue(idx, key, page, packed)
                elif packed is not None:
                    page, ready = transfers.submit(pinned, page, compute, packed)
                else:
                    page, ready = transfers.submit(pinned, page, compute)
                pool.async_pages += 1
            elif page is not None:
                with torch.inference_mode():
                    if packed is not None:
                        restore_into(packed, page)
                    else:
                        page.copy_(host, non_blocking=True)
            else:
                page = host.to(cache.device, non_blocking=True)
            pool.transfer_bytes += transfer_bytes(host)
            pool.packed_pages += packed is not None
            if tier == 2:
                cache.gpu[key] = page
                self.invalidate_residency()
                cache.ram.pop(key, None)
                if victim is None:
                    gpu_room -= self.page_bytes
                    if self.local is None and pool._growth_left is not None:
                        pool._growth_left -= self.page_bytes
            elif self.local is not None and not cache.safe_mode and gpu_room >= self.page_bytes:
                self.local[idx] = page
                gpu_room -= self.page_bytes
            yield page, ready

    def _routes(self, top_k_index, device):
        # The top-k gate stays untouched. Stable integer ordering preserves the
        # exact eager sequence (expert ID, top-k position, token).
        ids = top_k_index.T.contiguous().reshape(-1)
        tokens = top_k_index.shape[0]
        if ids.is_cuda and not self.pool.reference_mode:
            edges = self.pool.route_edges
            if (edges is None or edges.device != ids.device or edges.dtype != ids.dtype
                    or edges.numel() != self.num_experts + 2):
                edges = torch.arange(self.num_experts + 2, device=ids.device, dtype=ids.dtype)
                self.pool.route_edges = edges
            return _device_routes(ids, edges, tokens)
        ids = ids.cpu().numpy()
        if ids.min() < 0 or ids.max() > self.num_experts:
            raise ValueError("Invalid Qwen4 router index.")
        counts = np.bincount(ids, minlength=self.num_experts + 1)[:self.num_experts]
        order = np.argsort(ids, kind="stable")[:int(counts.sum())]
        return counts, torch.from_numpy(np.stack(np.divmod(order, tokens))).to(device)

    def forward(self, hidden_states, top_k_index, top_k_weights, *, route_coords=None):
        output = torch.zeros_like(hidden_states)
        if not top_k_index.numel():
            return output
        schedule = self.pool.schedule
        if (schedule is not None and not self.pool.checking and top_k_index.is_cuda
                and top_k_index.dtype == torch.long and schedule.can_prefill(self, hidden_states)
                and _plain_silu(self.act_fn)):
            return schedule.prefill(self, hidden_states, top_k_index, top_k_weights, output)
        if (schedule is not None and not self.pool.checking
                and schedule.can_run(self, hidden_states) and _plain_silu(self.act_fn)
                and top_k_index.dtype == torch.long and top_k_index.is_cuda):
            return schedule.execute(self, hidden_states, top_k_index, top_k_weights, output, route_coords)
        counts, coordinates = self._routes(top_k_index, hidden_states.device)
        active = np.flatnonzero(counts)
        if not active.size:
            return output
        if not self.pool.checking:
            self._rank(active)
        self.pool.active += len(active)
        self.pool.possible += self.num_experts
        dispatch = self.pool.dispatch
        if (self.pool.reference_mode or torch.is_grad_enabled()
                or not _plain_silu(self.act_fn)):
            dispatch = None
        offsets = [0, *counts[active].cumsum().tolist()]
        first = 0
        with ExitStack() as stack:
            for pages in self._fetch(active.tolist(), {}, stack):
                ends = offsets[first:first + len(pages) + 1]
                first += len(pages)
                if dispatch is not None:
                    dispatch(output, hidden_states, coordinates, top_k_weights,
                             pages, ends, self.shapes[1][2])
                    self.pool.native_pages += len(pages)
                    continue
                for j, page in enumerate(pages):
                    pos, tokens = coordinates[:, ends[j]:ends[j + 1]].unbind()
                    up = page[:self.up_size].view(self.shapes[0][1:])
                    down = page[self.up_size:].view(self.shapes[1][1:])
                    gate, value = F.linear(hidden_states[tokens], up).chunk(2, dim=-1)
                    partial = F.linear(self.act_fn(gate) * value, down)
                    partial = partial * top_k_weights[tokens, pos, None]
                    output.index_add_(0, tokens, partial.to(output.dtype))
        return output


def _plain_silu(fn):
    if fn is F.silu:
        return True
    if not isinstance(fn, nn.Module) or fn._forward_hooks or fn._forward_pre_hooks:
        return False
    return ((type(fn) is nn.SiLU and not fn.inplace)
            or (type(fn).__module__ == "transformers.activations"
                and type(fn).__name__ == "SiLUActivation" and "forward" not in vars(fn)))


def _device_routes(ids, edges, tokens):
    ordered, order = torch.sort(ids, stable=True)
    # Fixed-size boundary vector: no nonzero() synchronization per expert.
    # Only the CPU page manager needs offsets. Token indices never leave CUDA.
    bounds = torch.searchsorted(ordered, edges, out_int32=True)
    coordinates = torch.stack((order // tokens, order % tokens))
    ends = bounds.cpu().numpy()
    if ends[0] or ends[-1] != ids.numel():
        raise ValueError("Invalid Qwen4 router index.")
    # The last bucket is the router's sentinel; it contributes no output.
    return np.diff(ends[:-1]), coordinates[:, :int(ends[-2])]


def prepare_experts(text, entries, prefix, pool):
    from .qwen4_schedule import install_overlap

    modules = []
    for i, layer in enumerate(text.layers):
        name = f"{prefix}.layers.{i}.mlp.experts"
        experts = PagedExperts(layer.mlp.experts, entries, name, pool)
        layer.mlp.experts = experts.eval()
        install_overlap(layer.mlp)
        modules.append(experts)
    return modules
