# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bounded GPU scheduling for unquantized Qwen4 generation."""

from contextlib import ExitStack
from types import MethodType

import numpy as np
import torch

from .utils import print


def route_plan(ids, resident, edges):
    """Positive counts are device hits, negative counts require staging."""
    ordered, order = torch.sort(ids.T.contiguous().reshape(-1), stable=True)
    bounds = torch.searchsorted(ordered, edges, out_int32=True)
    counts = bounds[1:-1] - bounds[:-2]
    signed = torch.where(resident, counts, -counts)
    meta = torch.cat((bounds[:1], signed, bounds[-1:]))
    coords = torch.stack((order // ids.shape[0], order % ids.shape[0]))
    return meta, coords


def unpack_plan(meta, size):
    if meta[0] != 0 or meta[-1] != size:
        raise ValueError("Invalid Qwen4 router index.")
    signed = meta[1:-1]
    active = np.flatnonzero(signed)
    counts = signed[active]
    offsets = [0, *np.abs(counts).cumsum().tolist()]
    return active, offsets, counts > 0


class DecodePlan:
    """One fixed decode shape, shared across layers. No captured model pointers."""

    def __init__(self, device, count, rows, top_k, stream):
        self.ids = torch.zeros((rows, top_k), device=device, dtype=torch.long)
        self.mask = torch.zeros(count, device=device, dtype=torch.bool)
        self.edges = torch.arange(count + 2, device=device)
        self.host = torch.empty(count + 2, dtype=torch.int32, pin_memory=True)
        self.graph = None
        self.replays = 0
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                route_plan(self.ids, self.mask, self.edges)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph, stream=stream):
                    self.meta, self.coords = route_plan(self.ids, self.mask, self.edges)
                self.graph = graph
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    raise
                print(f"* Qwen4 CUDA Graph unavailable · eager integer routing ({exc})")
        torch.cuda.current_stream(device).wait_stream(stream)

    @torch.inference_mode()
    def run(self, ids, resident):
        if self.graph is not None and ids.shape == self.ids.shape:
            self.ids.copy_(ids)
            self.mask.copy_(resident)
            self.graph.replay()
            self.replays += 1
            meta, coords = self.meta, self.coords
        else:
            meta, coords = route_plan(ids, resident, self.edges)
        self.host.copy_(meta, non_blocking=True)
        return coords


class ProjectionGraphs:
    """A bounded, shared scratch window for repeated single-expert linear calls.

    Replay reads only private buffers or fixed, leased staging slots. A cache
    eviction cannot invalidate graph pointers. No token padding or GEMM changes.
    """
    width = 4

    def __init__(self, stream, layer, shape, project, *, width=4):
        device = stream.device
        rows, top_k = shape
        self.width = width
        self.mid = layer.shapes[1][2]
        dim = layer.shapes[1][1]
        self.project = project
        self.graphs = {}
        self.pages_run = 0
        self.replays = 0
        self.direct = {}
        self.direct_pages = 0
        self.direct_checked = set()
        self._next_index = 0
        self._index_slots = [
            (torch.empty(rows * top_k, dtype=torch.long, pin_memory=True), torch.cuda.Event())
            for _ in range(4)
        ]
        bf = dict(device=device, dtype=torch.bfloat16)
        self.x = torch.zeros((rows, dim), **bf)
        self.scales = torch.zeros((rows, top_k), **bf)
        self.coords = torch.zeros((2, rows * top_k), device=device, dtype=torch.long)
        max_count = min(4, rows * top_k // self.width)
        self.take = torch.zeros(self.width * max_count, device=device, dtype=torch.long)
        self.partials = torch.empty((self.width * max_count, dim), **bf)
        self.flat = torch.zeros(layer.size * self.width, **bf)
        self.pages = list(self.flat.view(self.width, -1).unbind())
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for count in range(1, max_count + 1):
                ranges = [v for i in range(self.width) for v in (i * count, count)]
                for _ in range(2):
                    self._window(count, ranges)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self._window(count, ranges)
                self.graphs[count] = graph
        torch.cuda.current_stream(device).wait_stream(stream)

    def _window(self, count, ranges, pages=None):
        coords = self.coords.index_select(1, self.take[:self.width * count])
        self.project(self.partials, self.x, coords, self.scales,
                     self.pages if pages is None else pages, ranges, self.mid)

    def bind_staging(self, stream, transfers):
        """Capture only the dominant one-token case in aligned fixed slots.

        Each window stays leased through its last projection on the main
        stream. The transfer ring waits on that consumer before overwriting
        a slot. Do not capture cache entries or per-call allocations.
        """
        windows = getattr(transfers, "device_windows", None)
        if (windows is None or windows.shape[1] < self.width or 1 not in self.graphs
                or windows.shape[2] != self.pages[0].numel()):
            return
        stream.wait_stream(transfers.stream)
        ranges = [v for i in range(self.width) for v in (i, 1)]
        try:
            with torch.cuda.stream(stream):
                for slot in windows:
                    for start in range(0, len(slot) - self.width + 1, self.width):
                        pages = list(slot[start:start + self.width].unbind())
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=stream):
                            self._window(1, ranges, pages)
                        # Keep the views alive along with their captured addresses.
                        self.direct[tuple(p.data_ptr() for p in pages)] = (graph, pages)
        finally:
            transfers.stream.wait_stream(stream)
            torch.cuda.current_stream(stream.device).wait_stream(stream)

    def _indices(self, positions):
        # A host slot cannot be mutated until all of its previous H2D reads
        # complete. If the ring is busy, let PyTorch lease a fresh pinned row.
        host, done = self._index_slots[self._next_index]
        if not done.query():
            return torch.tensor(positions, dtype=torch.long, pin_memory=True), None
        self._next_index = (self._next_index + 1) % len(self._index_slots)
        host.numpy()[:len(positions)] = positions
        return host, done

    def _replay(self, length, group):
        if self.direct and length == 1:
            key = tuple(p.data_ptr() for p in group)
            bound = self.direct.get(key)
            if bound is not None:
                bound[0].replay()
                if key not in self.direct_checked:
                    # Check the actual device pages once per bound address.
                    # Keep the original copy-based result on any discrepancy.
                    candidate = self.partials[:self.width].clone()
                    torch.cat(group, out=self.flat)
                    self.graphs[1].replay()
                    if torch.equal(candidate.view(torch.int16),
                                   self.partials[:self.width].view(torch.int16)):
                        self.direct_checked.add(key)
                    else:
                        self.direct.pop(key)
                    return
                self.direct_pages += self.width
                return
        torch.cat(group, out=self.flat)
        self.graphs[length].replay()

    @torch.inference_mode()
    def run(self, parts, x, coords, weights, pages, ranges, mid):
        if (x.shape != self.x.shape or weights.shape != self.scales.shape
                or weights.dtype != self.scales.dtype or mid != self.mid
                or len(pages) < self.width):
            self.project(parts, x, coords, weights, pages, ranges, mid)
            return
        buckets = {k: [] for k in self.graphs}
        tail, offsets, ready, positions = [], [], [], []
        for i, page in enumerate(pages):
            start, length = ranges[2*i:2*i+2]
            if length not in buckets:
                tail.append(page)
                offsets.extend((start, length))
                continue
            group = buckets[length]
            group.append((start, page))
            if len(group) == self.width:
                ready.append((length, [p for _, p in group]))
                for base, _ in group:
                    positions.extend(range(base, base + length))
                group.clear()
        for length, group in buckets.items():
            for start, page in group:
                tail.append(page)
                offsets.extend((start, length))
        if ready:
            self.x.copy_(x)
            self.scales.copy_(weights)
            self.coords.copy_(coords)
            indices, done = self._indices(positions)
            cursor = 0
            try:
                for length, group in ready:
                    n = length * self.width
                    self.take[:n].copy_(indices[cursor:cursor+n], non_blocking=True)
                    cursor += n
                    self._replay(length, group)
                    parts.index_copy_(0, self.take[:n], self.partials[:n])
                    self.pages_run += self.width
                    self.replays += 1
            finally:
                if done is not None:
                    done.record(torch.cuda.current_stream(x.device))
        if tail:
            self.project(parts, x, coords, weights, tail, offsets, mid)


class OrderedSumGraph:
    """Replay exactly one BF16 addition per token for each routed contribution."""

    def __init__(self, stream, rows, top_k, dim, fallback):
        self.fallback = fallback
        self.replays = 0
        device = stream.device
        self.tokens = torch.arange(rows, device=device)
        self.order = self.tokens.repeat(top_k)
        self.parts = torch.zeros((rows * top_k, dim), device=device, dtype=torch.bfloat16)
        self.output = self.parts.new_empty((rows, dim))
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._sum()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self._sum()
        torch.cuda.current_stream(device).wait_stream(stream)

    def _sum(self):
        # The input is already sorted by expert ID. A stable sort by token
        # retains that order within each row. No reduction tree or FP32 sum.
        order = self.order.argsort(stable=True)
        rows, dim = self.output.shape
        grouped = self.parts.index_select(0, order).view(rows, -1, dim)
        self.output.zero_()
        for step in grouped.unbind(1):
            self.output.index_add_(0, self.tokens, step)

    @torch.inference_mode()
    def run(self, output, coords, parts, offsets):
        # Only the full top-k case has exactly k entries per token. With a
        # masked sentinel, keep the original expert-by-expert accumulation.
        if (output.shape != self.output.shape or parts.shape != self.parts.shape
                or offsets[-1] != self.order.numel()):
            self.fallback(output, coords, parts, offsets)
            return
        self.order.copy_(coords[1])
        self.parts.copy_(parts)
        self.graph.replay()
        output.copy_(self.output)
        self.replays += 1


class GpuSchedule:
    """Keep the host page manager out of the resident expert compute path."""

    def __init__(self, device, count, rows=8, top_k=8, layer=None):
        self.side = torch.cuda.Stream(device=device)
        self.plan = DecodePlan(device, count, rows, top_k, self.side)
        self.ready = torch.cuda.Event()
        self.metadata_waits = self.metadata_calls = 0
        self.page_plan = torch.ops.heretic_qwen4.page_plan.default
        self.project = torch.ops.heretic_qwen4.project_ranges.default
        self.reduce = torch.ops.heretic_qwen4.reduce_ordered.default
        self.checked = set()
        self.hits = self.misses = self.shared = 0
        self.disabled = False
        self.pairs = self.reused = 0
        self.prefill_pairs = self.prefill_reused = 0
        self.prefill_checked = set()
        self.prefill_disabled = False
        self.hot = None
        self.cold = None
        self.peer = None
        self.ordered = None
        if (layer is not None and self.plan.graph is not None
                and layer.page_bytes * ProjectionGraphs.width <= 32 * 1024**2
                and rows * top_k >= ProjectionGraphs.width):
            try:
                self.hot = ProjectionGraphs(self.side, layer, (rows, top_k), self.project)
                # Separate graph-owned storage for the main stream. Never reuse
                # the resident stream's scratch until the streams have joined.
                self.cold = ProjectionGraphs(self.side, layer, (rows, top_k), self.project, width=2)
            except (MemoryError, RuntimeError) as exc:
                print(f"* Qwen4 projection graph unavailable · eager BF16 ({exc})")
            if top_k <= 16:
                try:
                    self.ordered = OrderedSumGraph(self.side, rows, top_k, layer.shapes[1][1], self.reduce)
                    self.reduce = self.ordered.run
                except (MemoryError, RuntimeError) as exc:
                    print(f"* Qwen4 ordered sum graph unavailable · original BF16 sum ({exc})")
        if self.cold is not None:
            try:
                self.peer = DecodePlan(device, count, rows, top_k, self.side)
            except (MemoryError, RuntimeError) as exc:
                print(f"* Qwen4 second route plan unavailable · one batch ({exc})")
            try:
                self.cold.bind_staging(self.side, layer.pool.transfers)
            except (MemoryError, RuntimeError) as exc:
                self.cold.direct.clear()
                print(f"* Qwen4 direct staging graph unavailable · private buffer ({exc})")

    def report(self):
        if self.disabled:
            return "GPU overlap disabled · serial BF16"
        routes = self.plan.replays + (self.peer.replays if self.peer else 0)
        return (f"GPU-first {self.hits} · streamed {self.misses} · shared {self.shared} · "
                f"paired layers {self.pairs} · H2D saved {self.reused} pages · "
                f"prefill pairs {self.prefill_pairs} · shared pages {self.prefill_reused} · "
                f"direct graph pages {self.cold.direct_pages if self.cold else 0} · "
                f"graph {routes} · graphed experts {self.hot.pages_run if self.hot else 0}"
                f"/{self.cold.pages_run if self.cold else 0} (side/main) "
                f"· ordered sums {self.ordered.replays if self.ordered else 0} "
                f"· route waits {self.metadata_waits}/{self.metadata_calls} "
                f"· checked {len(self.checked)}")

    def _paired_prefill(self, layer):
        pipeline = layer.pool.pipeline
        return (self.peer is not None and pipeline is not None and pipeline.paired
                and not pipeline.decoding)

    def can_prefill(self, layer, x):
        return (self._paired_prefill(layer) and not self.prefill_disabled
                and not self.disabled and not layer.pool.reference_mode
                and layer.pool.dispatch is not None and layer.local is None
                and x.is_cuda and x.dtype == torch.bfloat16 and not torch.is_grad_enabled())

    def can_run(self, layer, x):
        return (not self.disabled and not torch.is_grad_enabled() and x.is_cuda
                and x.dtype == torch.bfloat16 and not layer.pool.cache.safe_mode
                and layer.local is None and 0 < x.shape[0] <= 32
                and not self._paired_prefill(layer)
                and layer.num_experts == self.plan.mask.numel())

    def prefill(self, layer, x, ids, weights, output):
        # Rendezvous at the original experts call, regardless of the two
        # prompt lengths. Shared expert, gate and KV states remain independent.
        result = layer.pool.pipeline.exchange(
            ("prefill", layer.cache_index), (x, ids, weights, output),
            lambda a, b: self._prefill_pair(layer, a, b),
        )
        if result is None:
            from .qwen4_pipeline import PipelineMismatch

            raise PipelineMismatch("Qwen4 prefill peer ended before the expert exchange")
        return result

    def _prefill_pair(self, layer, a, b):
        """Stage each distinct expert once. Preserve each lane's ATen calls."""
        pool = layer.pool
        lanes = a, b
        routes = [layer._routes(ids, x.device) for x, ids, _, _ in lanes]
        # A sorted union makes each lane's offsets contiguous even when an
        # expert belongs only to the other lane. No concatenation of tokens.
        union = np.flatnonzero((routes[0][0] > 0) | (routes[1][0] > 0)).tolist()
        ends = []
        for counts, _ in routes:
            active = np.flatnonzero(counts)
            if active.size:
                layer._rank(active)
            pool.active += len(active)
            pool.possible += layer.num_experts
            ends.append([0, *counts[union].cumsum().tolist()])
        # Do not repurpose a page that is still needed by the other lane.
        protected = {i for i in union if layer.pages[i] in pool.cache.gpu}
        cursor = 0
        with ExitStack() as stack:
            windows = layer._fetch(union, {}, stack, protected) if union else ()
            for pages in windows:
                for lane, (x, _, weights, output) in enumerate(lanes):
                    offsets = ends[lane]
                    selected = []
                    spans = [offsets[cursor]]
                    for i, page in enumerate(pages, cursor):
                        if offsets[i+1] != offsets[i]:
                            selected.append(page)
                            spans.append(offsets[i+1])
                    if selected:
                        pool.dispatch(output, x, routes[lane][1], weights, selected,
                                      spans, layer.shapes[1][2])
                        pool.native_pages += len(selected)
                cursor += len(pages)
        if cursor != len(union):
            raise RuntimeError("Incomplete Qwen4 prefill expert window")
        self.prefill_pairs += 1
        self.prefill_reused += np.count_nonzero((routes[0][0] > 0) & (routes[1][0] > 0))
        if layer.cache_index not in self.prefill_checked:
            pool.checking = True
            try:
                reference = tuple(layer.forward(x, ids, weights) for x, ids, weights, _ in lanes)
            finally:
                pool.checking = False
            if any(not torch.equal(ref.view(torch.int16), lane[3].view(torch.int16))
                   for ref, lane in zip(reference, lanes)):
                self.prefill_disabled = True
                print(f"* Qwen4 prefill mismatch at layer {layer.cache_index} · serial prefill")
                return reference
            self.prefill_checked.add(layer.cache_index)
        return a[3], b[3]

    def start_route(self, layer, ids):
        # Issue the first lane's tiny D2H before handing over to its peer.
        # Both packets are ordered on the same caller stream. One event after
        # the last packet covers both, including on a non-default stream.
        pipeline = layer.pool.pipeline
        paired = self.peer is not None and pipeline is not None and pipeline.decoding
        second = paired and pipeline.pending is not None
        plan = self.peer if second else self.plan
        coords = plan.run(ids, layer.resident_mask())
        if not paired or second:
            self.ready.record(torch.cuda.current_stream(ids.device))
        return coords

    def _placement(self, layer, hosts, sizes):
        pool = layer.pool
        self.metadata_calls += 1
        if not self.ready.query():
            self.metadata_waits += 1
            self.ready.synchronize()
        layout = self.page_plan(hosts, sizes)
        # Masks are snapshots. If a pressure trim removed a row, invalidate
        # only that hit and plan again before obtaining any cache leases.
        for attempt in range(2):
            try:
                resident = [[pool.cache.gpu[layer.pages[i]] for i in layout[3+5*j]]
                            for j in range(len(hosts))]
                break
            except KeyError:
                if attempt:
                    raise
                layer.invalidate_residency()
                for j, host in enumerate(hosts):
                    signed = host.numpy()
                    for i in layout[3+5*j]:
                        if layer.pages[i] not in pool.cache.gpu:
                            signed[1+i] = -abs(signed[1+i])
                layout = self.page_plan(hosts, sizes)
        protected = set()
        saved = -len(layout[0])
        for j in range(len(hosts)):
            active, hot = layout[1+5*j], layout[3+5*j]
            if active:
                layer._rank(active)
            protected.update(hot)
            pool.active += len(active)
            pool.possible += layer.num_experts
            saved += len(active) - len(hot)
        return layout[0], layout[2::5], resident, layout[4::5], layout[5::5], protected, saved

    def execute(self, layer, x, ids, weights, output, coords=None):
        pipeline = layer.pool.pipeline
        if coords is None:
            coords = self.start_route(layer, ids)
        if self.peer is not None and pipeline is not None and pipeline.decoding:
            return pipeline.exchange(
                ("experts", layer.cache_index), ((x, ids, weights, output), coords),
                lambda a, b: self.execute_pair(layer, a[0], b[0], coords=(a[1], b[1])),
            )
        main = torch.cuda.current_stream(x.device)
        parts = x.new_empty((ids.numel(), x.shape[1]))
        self.side.wait_stream(main)
        missing, (offsets,), (resident,), (ready_ranges,), (cold_ranges,), protected, _ = (
            self._placement(layer, [self.plan.host], [ids.numel()])
        )
        pool = layer.pool
        mid = layer.shapes[1][2]
        try:
            if resident:
                with torch.cuda.stream(self.side):
                    project = self.hot.run if self.hot is not None else self.project
                    project(parts, x, coords, weights, resident, ready_ranges, mid)
                pool.on_gpu += len(resident)
            # Copies and the original, independent BF16 linear calls overlap
            # with the resident stream. Never recycle its input weights here.
            if missing:
                cursor = 0
                with ExitStack() as stack:
                    for pages in layer._fetch(missing, {}, stack, protected):
                        end = cursor + 2 * len(pages)
                        project = self.cold.run if self.cold is not None else self.project
                        project(parts, x, coords, weights, pages, cold_ranges[cursor:end], mid)
                        cursor = end
                if cursor != len(cold_ranges):
                    raise RuntimeError("Incomplete Qwen4 expert window")
        finally:
            # Protect the graph scratch, page references and temporary outputs
            # on exceptional exits too. Only the caller stream owns these.
            main.wait_stream(self.side)
        self.reduce(output, coords, parts, offsets)
        pool.native_pages += len(resident) + len(missing)
        self.hits += len(resident)
        self.misses += len(missing)
        return output

    def execute_pair(self, layer, a, b, *, coords=None):
        """Two independent routes, one union of immutable pages, two ordered sums."""
        pool = layer.pool
        main = torch.cuda.current_stream(a[0].device)
        plans = self.plan, self.peer
        batches = a, b
        if coords is None:
            mask = layer.resident_mask()
            coords = [plan.run(batch[1], mask) for plan, batch in zip(plans, batches)]
            self.ready.record(main)
        partials = [x.new_empty((ids.numel(), x.shape[1])) for x, ids, _, _ in batches]
        self.side.wait_stream(main)
        missing, offsets, resident, ranges, spans, protected, saved = self._placement(
            layer, [plan.host for plan in plans], [batch[1].numel() for batch in batches],
        )
        mid = layer.shapes[1][2]
        hot = self.hot.run if self.hot is not None else self.project
        cold = self.cold.run if self.cold is not None else self.project

        def launch_resident():
            # The transfer stream has already started filling the first window.
            # Run independent resident projections before waiting for its event.
            if resident[0]:
                with torch.cuda.stream(self.side):
                    hot(partials[0], a[0], coords[0], a[2], resident[0], ranges[0], mid)
            if resident[1]:
                cold(partials[1], b[0], coords[1], b[2], resident[1], ranges[1], mid)

        try:
            if missing:
                cursor = 0
                with ExitStack() as stack:
                    windows = layer._fetch(missing, {}, stack, protected, on_staged=launch_resident)
                    for pages in windows:
                        for lane, (x, _, weights, _) in enumerate(batches):
                            selected, slices = [], []
                            for index, page in enumerate(pages, cursor):
                                start, length = spans[lane][2*index:2*index+2]
                                if length:
                                    selected.append(page)
                                    slices.extend((start, length))
                            if selected:
                                cold(partials[lane], x, coords[lane], weights, selected, slices, mid)
                        cursor += len(pages)
                if cursor != len(missing):
                    raise RuntimeError("Incomplete paired Qwen4 expert window")
            else:
                launch_resident()
        finally:
            main.wait_stream(self.side)
        for lane, batch in enumerate(batches):
            self.reduce(batch[3], coords[lane], partials[lane], offsets[lane])
        hits = len(resident[0]) + len(resident[1])
        pool.on_gpu += hits
        pool.native_pages += hits + len(missing) + saved
        self.hits += hits
        self.misses += len(missing)
        self.reused += saved
        self.pairs += 1
        return a[3], b[3]


def _parallel_moe(block, hidden_states):
    layer = block.experts
    schedule = layer.pool.schedule
    flat = hidden_states.view(-1, hidden_states.shape[-1])
    if (schedule is None or not schedule.can_run(layer, flat) or block.training
            or block.shared_expert._forward_hooks or block.shared_expert._forward_pre_hooks):
        return type(block).forward(block, hidden_states)
    # Same expressions as the installed Qwen4MoeTextSparseMoeBlock. Both
    # branches only read flat; the final addition remains on the owning stream.
    main = torch.cuda.current_stream(flat.device)
    side = schedule.side
    side.wait_stream(main)
    try:
        _, weights, ids = block.gate(flat)
        coords = schedule.start_route(layer, ids)
        with torch.cuda.stream(side):
            shared = block.shared_expert(flat)
            shared = torch.sigmoid(block.shared_expert_gate(flat)) * shared
            shared.record_stream(main)
        routed = layer(flat, ids, weights, route_coords=coords)
    finally:
        main.wait_stream(side)
    schedule.shared += 1
    result = (routed + shared).reshape_as(hidden_states)
    # Compare every layer and decode batch shape on its first real use. The
    # reference uses the CPU stable sort and serial eager projection/accumulation.
    pipeline = layer.pool.pipeline
    lane = pipeline.turn if pipeline is not None and pipeline.decoding else None
    key = (layer.cache_index, tuple(hidden_states.shape), lane)
    if key not in schedule.checked:
        pool = layer.pool
        pool.checking = True
        try:
            reference = type(block).forward(block, hidden_states)
        finally:
            pool.checking = False
        if not torch.equal(reference.view(torch.int16), result.view(torch.int16)):
            schedule.disabled = True
            print(f"* Qwen4 BF16 mismatch at layer {layer.cache_index} · using serial reference")
            return reference
        schedule.checked.add(key)
    return result


def install_overlap(block):
    cls = type(block)
    if (cls.__name__ == "Qwen4MoeTextSparseMoeBlock"
            and cls.__module__ == "transformers.models.qwen4_moe.modeling_qwen4_moe"
            and "forward" not in vars(block)):
        block.forward = MethodType(_parallel_moe, block)
