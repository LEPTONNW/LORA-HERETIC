# SPDX-License-Identifier: AGPL-3.0-or-later
"""Versioned mixed-context GSQ schedule for new Balance, High and High+ jobs."""
from __future__ import annotations

import hashlib
import math
from contextlib import nullcontext
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from .quant_plus import LENGTH, JOINT_WINDOWS, Cohorts
from .quant_plus_state import check_pause

RECIPE = "mixed-output-kl-v1"
VALID_UNITS = (1,)*26 + (4, 4, 8, 8, 16, 16)
# One cycle contains 80 pages of raw text and packed chats. Long sequences use
# only raw pages. A 1K page of independent chats always keeps its own resets.
CYCLE = tuple(({3:(4,), 9:(8,), 17:(16,), 19:(1,)*4}).get(i, (1,)*3)
              for i in range(20))
RAW_SHORT = (0, 10)
PAGES = sum(sum(batch) for batch in CYCLE)
INTERVAL = 50
PATIENCE = 4
MIN_DELTA = .001
DISTILL = .1
OUTPUT_EVERY = 1
TAIL = 6
TAIL_LR = .5
TAIL_BOUND = .025
POINTS = 8


def spans(units):
    start = 0
    result = []
    for n in units:
        result.append(slice(start, start+n))
        start += n
    return result


def view(x, s):
    return x[s].reshape(1, -1, x.shape[-1])


def histogram(units, width):
    return dict(sorted(Counter(str(n*width) for n in units).items(), key=lambda item:int(item[0])))


@dataclass(frozen=True)
class Schedule:
    windows: int
    length: int = LENGTH
    percent: int | None = None
    token_limit: int | None = None

    def __post_init__(self):
        if self.windows < PAGES or not (self.windows-1)*self.length < self.tokens <= self.windows*self.length:
            raise ValueError("Incomplete mixed GSQ training budget")

    @property
    def tokens(self):
        return self.token_limit if self.token_limit is not None else self.windows * self.length

    @property
    def steps(self):
        return math.ceil(self.windows/4)

    @property
    def interval(self):
        # Keep the largest High+ run to about 20 full decoder sweeps per layer.
        return INTERVAL * math.ceil(self.steps/1000)

    def cohort(self, step):
        if not 0 <= step < self.steps:
            raise IndexError(step)
        cycle, batch = divmod(step, len(CYCLE))
        count = min(PAGES, self.windows-cycle*PAGES)
        if count < PAGES:
            first = step*4
            lengths = tuple(min(self.length,self.tokens-i*self.length)
                            for i in range(first,min(first+4,self.windows)))
            return cycle*PAGES, count, batch*4, lengths
        lengths = [n*self.length for n in CYCLE[batch]]
        if step == self.steps-1:
            lengths[-1] -= self.windows*self.length - self.tokens
        return (cycle * PAGES, PAGES, sum(map(len, CYCLE[:batch])),
                tuple(lengths))

    def usage(self, steps):
        cycles = min(steps // len(CYCLE), self.windows // PAGES)
        remainder = steps - cycles*len(CYCLE)
        counts = Counter(str(n*self.length) for batch in CYCLE for n in batch)
        counts = Counter({k:n*cycles for k,n in counts.items()})
        tokens = cycles*PAGES*self.length
        for i in range(steps-remainder, steps):
            lengths = self.cohort(i)[-1]
            counts.update(map(str,lengths))
            tokens += sum(lengths)
        if steps == self.steps and remainder == 0 and tokens > self.tokens:
            counts[str(self.length)] -= 1
            counts[str(self.length-(tokens-self.tokens))] += 1
            tokens = self.tokens
        return tokens, counts.total(), dict(+counts)

    def kl_steps(self, *, middle=False):
        """Zero-based steps starting on a raw 1K page, including partial cycles."""
        steps = range(0, self.steps, self.interval)
        if not middle:
            return tuple(steps)
        # A 25-step offset can land on packed chat or part of a long sequence.
        # Use the nearest earlier multiple of ten for the extra KL update.
        half = (self.interval // 20) * 10
        return tuple(i for start in steps for i in (start, start+half) if i < self.steps)

    def anchors(self, *, middle=False):
        # One actual training example at each KL update. Never use a dev row.
        pages = []
        for i in self.kl_steps(middle=middle):
            cycle, batch = divmod(i, len(CYCLE))
            if batch not in RAW_SHORT:
                raise ValueError("KL update must start on a single raw page")
            start,count,offset,_ = self.cohort(i)
            pages.append(start + (sum(map(sum,CYCLE[:batch])) if count == PAGES else offset))
        return pages


def plateau(trials, before):
    """Small improvements accumulate against the last material improvement."""
    best = before
    stale = 0
    for trial in trials:
        score = trial["nmse"]
        if score < best * (1 - MIN_DELTA):
            best, stale = score, 0
        else:
            stale += 1
    return stale >= PATIENCE


def protect_tail(before, after):
    return (before.keys() == after.keys() and
            all(math.isfinite(after[k]) and after[k] <= v for k,v in before.items()))


def _arrange(data, indices, units, eos):
    ids, pos, seg = (np.asarray(v[indices], dtype="<i4") for v in data)
    if len(ids) != sum(units) or ids.shape != pos.shape or pos.shape != seg.shape:
        raise ValueError("Invalid mixed-context GSQ pages")
    for s in spans(units):
        if s.stop-s.start == 1:
            continue
        if seg[s].any():
            raise ValueError("Cannot join packed chat windows")
        # Preserve token budget and make document boundaries explicit. These
        # are packed documents, not purported 16K excerpts of one document.
        ids[s.start:s.stop-1, -1] = eos
        pos[s] = np.arange(pos[s].size).reshape(pos[s].shape)
    return ids, pos, seg


@dataclass
class Plan:
    budget: Schedule
    training: tuple | None
    validation: tuple
    signature: dict
    paged: object = None
    eos: int | None = None
    order: list | None = None

    def read(self, start, count):
        if self.paged is None:
            return tuple(a[start:start+count] for a in self.training)
        data = self.paged.read_batch(start, count)
        if count < PAGES:
            return data
        return arrange_cycle(data, self.order[start:start+count], self.eos, start//PAGES)

    def anchors(self, *, middle=False):
        pages = []
        for page in self.budget.anchors(middle=middle):
            start = page // PAGES * PAGES
            data = self.read(start, min(PAGES, self.budget.windows-start))
            pages.append([a[page-start] for a in data])
        return tuple(torch.from_numpy(np.stack(rows)).long() for rows in zip(*pages,strict=True))


def arrange_cycle(data, labels, eos, cycle=0):
    """Keep the input mixture local even if a layer stops after a few cycles."""
    plain = [i for i,row in enumerate(data[2]) if not row.any()]
    if len(plain) < 30:
        raise ValueError("Too few independent raw pages for long-context training")
    # Group by language or topic inside a cycle. The two anchors are raw.
    # Rotate topics to avoid overrepresenting alphabetically earlier labels.
    groups = sorted(set(labels))
    ranks = {label:(i-cycle)%len(groups) for i,label in enumerate(groups)}
    used = sorted(plain, key=lambda i:ranks[labels[i]])[:30]
    long = iter(used)
    short = iter(sorted(set(range(PAGES))-set(used)))
    indices, units = [], []
    for step,batch in enumerate(CYCLE):
        for j,width in enumerate(batch):
            source = long if width > 1 or (step in RAW_SHORT and j == 0) else short
            indices.extend(next(source) for _ in range(width))
            units.append(width)
    return _arrange(data, indices, units, eos)


def configure(job, folder, cache, plus):
    if plus:
        data, info = plus.prefix, plus.metadata
    else:
        data, info = job.joint_data, job.state["joint_calibration"]
    job.high_plan = prepare(job.state["block_recipe"],folder,cache,data,info,plus=plus)
    signature = job.high_plan.signature
    # The old check cadence was part of the data fingerprint. Keep that
    # fingerprint for the sealed 06 parent, but bind the new 07 policy separately.
    previous = job.state.get("block_data")
    if previous and previous.get("output_every") in (6, 10):
        signature["output_every"] = previous["output_every"]
    if job.state.get("block_data", signature) != signature:
        raise ValueError("GSQ mixed-context data changed on resume")
    if "block_data" not in job.state:
        job.save(block_data=signature)


def _extended_dev(folder, cache, plus):
    """Use the verified tail beyond the training quota, even at 100%."""
    from .quant_plus_unique import prepare_unique
    from .quant_plus_mix import schedule
    n = plus.budget.windows
    expanded = Schedule(n+160, percent=plus.budget.percent)
    extra = prepare_unique(folder, cache, plus.metadata["tokenizer"], expanded, plus.job,
                           validation_only=True)
    if extra.path != plus.path:
        raise ValueError("Validation and training caches differ")
    first = extra.read_batch(n, 80)
    second = extra.read_batch(n+80,80)
    rows = tuple(np.concatenate(pair) for pair in zip(first,second,strict=True))
    labels = schedule(n+160)[n:]
    raw = sorted([i for i,s in enumerate(rows[2]) if not s.any()],key=labels.__getitem__)
    chats = [i for i,s in enumerate(rows[2]) if s.any()]
    if len(raw) < 69 or len(chats) < 13:
        raise ValueError("Insufficient independent GSQ+ validation records")
    take = [j for pair in zip(raw[:13], chats[:13], strict=True) for j in pair] + raw[13:69]
    return rows, take, [labels[i] for i in take]


def prepare(recipe, folder, cache, data, info, *, plus=None):
    from . import quant_plus_mix as mix, quant_calibration as cal
    from .quant_plus import SEED_WINDOWS
    from tokenizers import Tokenizer
    mode = "high_plus" if plus else info["mode"]
    if recipe != RECIPE or (not plus and JOINT_WINDOWS.get(mode) != len(data[0])):
        raise ValueError("Incompatible mixed-context GSQ recipe")
    n = plus.budget.windows if plus else len(data[0])
    budget = (Schedule(n, percent=plus.budget.percent, token_limit=plus.budget.tokens)
              if plus else Schedule(n))
    order = mix.schedule(n)
    if n > SEED_WINDOWS:
        dev, take, dev_labels = _extended_dev(folder, cache, plus)
        tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
        sources = info["sources"]
    else:
        dev, take, dev_labels, tok, sources = _dev(folder, cache, info, n)
    eos = tok.token_to_id("<eos>")
    if eos is None:
        raise ValueError("Missing Gemma <eos> for mixed-context GSQ")
    if plus:
        training = None
    else:
        chunks = [arrange_cycle(tuple(a[i:i+PAGES] for a in data),order[i:i+PAGES],eos,i//PAGES)
                  for i in range(0,n,PAGES)]
        training = tuple(np.concatenate(rows) for rows in zip(*chunks,strict=True))
    validation = _arrange(dev, take, VALID_UNITS, eos)
    train_ids = {row.tobytes() for row in (training or data)[0]}
    if any(row.tobytes() in train_ids for row in validation[0]):
        raise ValueError("GSQ training and validation overlap")
    digest = hashlib.sha256()
    if plus:
        digest.update(info["sha256"].encode())
    for x in (*(training or ()), *validation):
        digest.update(memoryview(x).cast("B"))
    signature = dict(recipe=recipe, mode=mode, sha256=digest.hexdigest(), sources=sources, eos=eos,
                     train=budget.usage(budget.steps)[2], validation=histogram(VALID_UNITS,LENGTH),
                     validation_tokens=validation[0].size, validation_sources=dict(Counter(dev_labels)),
                     max_steps=budget.steps, interval=budget.interval, patience=PATIENCE, delta=MIN_DELTA,
                     kl_weight=DISTILL, kl_positions=POINTS, output_every=OUTPUT_EVERY,
                     tail=TAIL, tail_lr=TAIL_LR, tail_bound=TAIL_BOUND)
    print(f"GSQ · {mode} · training {signature['train']} · validation {signature['validation']} · "
          f"≤{budget.steps} updates · patience {PATIENCE} × {budget.interval}", flush=True)
    return Plan(budget, training, tuple(torch.from_numpy(a).long() for a in validation), signature,
                plus,eos,order)


def _dev(folder, cache, info, n):
    from . import quant_plus_mix as mix, quant_calibration as cal
    # Same prefix as RCO. Extend the cached raw pool only for validation.
    start = max(n,JOINT_WINDOWS["high"])
    ids, tok, order, _, sources, _, _ = mix.collect_mix(
        folder, cache, info["tokenizer"], start+sum(VALID_UNITS), "GSQ · validation", unique_refine=True)
    if cal._digest(ids[:n]) != info["source_sha256"]:
        raise ValueError("High GSQ source prefix changed")
    extra = ids[start:].copy()
    positions = np.broadcast_to(np.arange(LENGTH, dtype="<i4"), extra.shape).copy()
    segments = np.zeros_like(positions)
    for i in range(1, VALID_UNITS.count(1), 2):
        label = order[start+i]
        if label in mix.sources.CODE:
            label = "code"
        extra[i], positions[i], segments[i] = cal._chat_window(tok, label, extra[i])
    labels = order[start:]
    take = list(range(26)) + sorted(range(26,len(extra)),key=labels.__getitem__)
    return (extra, positions, segments), take, labels, tok, sources


def _layer(reader, cfg, i, pos, seg, layout, device, parts, teacher, *,
           cache=None, upload=None):
    """Load one frozen decoder layer, from either the BF16 reference or packed GGUF."""
    import dense31 as d
    from .quant_block import _context, NAMES

    dest = torch.device("cpu") if parts > 1 else device
    state = {}
    for name, key in d.paths(i).items():
        if name in NAMES.values():
            if teacher:
                from .quant_bf16 import cached_matrix
                value = cached_matrix(reader.store, key, dest, upload=upload, safe=parts > 1)
                if value is None:
                    value = reader.store.entries[key].load(torch.device("cpu"), d.bf, None)
                    if upload:
                        value = upload(value)
            else:
                value = None
                if dest.type == "cuda":
                    from .quant_cuda import decode
                    t = reader.tensors[reader.names[key]]
                    entry = reader.store.entries[key]
                    if t.n_elements != math.prod(entry.shape) or entry.dtype != "BF16":
                        raise ValueError(f"Wrong GSQ matrix layout: {key}")
                    decoded = decode(t.data, t.tensor_type, entry.shape, dest, upload=upload)
                    if decoded is not None:
                        value = decoded.to(d.bf)
                    del decoded
                if value is None:
                    value = reader.pair(key, i, measure=False, student_only=True)[1]
            state[name] = value.to(dest)
        else:
            state[name] = d.read(key, "cpu")
    block, ctx = _context(cfg, i, state, pos, seg, device, spans=layout, cache=cache)
    return block, ctx, {k:state[v] for k,v in NAMES.items() if v in state}


@torch.no_grad()
def replay(reader, cfg, begin, end, inputs, pos, seg, layout, device, parts, *,
           teacher=False, history=None):
    """Keep the current cohort on device when safe. The split path still streams."""
    from .quant_block import forward
    from .quant_pipeline import Transfers
    from .quant_sampling import GIB, device_room, host_room

    room = device_room(device) if device.type == "cuda" and parts == 1 else 0
    residuals = (2 + (end-begin if history is not None else 0))*inputs.nbytes
    resident = room >= 6*GIB + residuals
    prefetch = end-begin > 1 and room >= 8*GIB + residuals and host_room() >= GIB
    x = inputs.to(device if resident else "cpu")
    cache = {} if parts == 1 else None

    def load(i, upload=None):
        return _layer(reader, cfg, i, pos, seg, layout, device, parts, teacher,
                      cache=cache, upload=upload)

    with (Transfers(device, 1) if prefetch else nullcontext()) as pipe:
        indices = range(begin, end)
        layers = pipe.layers(indices, load) if pipe else ((i,load(i)) for i in indices)
        for i, (block, contexts, weights) in layers:
            check_pause()
            if history is not None:
                history.append(x)
            with (pipe.lane(0) if pipe else nullcontext()):
                out = torch.empty_like(x)
                for s, ctx in zip(layout, contexts, strict=True):
                    check_pause()
                    view(out, s).copy_(forward(block, view(x, s).to(device), weights, None, *ctx, parts)[1])
                x = out
            if pipe:
                pipe.join()
                # A later replay may reuse this lane while the caller is
                # still reading a retained hidden state on its main stream.
                if history is not None or i == end-1:
                    x.record_stream(pipe.main)
            del block, contexts, weights
    return x


class HighCohorts(Cohorts):
    """Carry 80 physical pages through a prefix as variable-length sequences."""
    def __init__(self, plan, job, reader):
        from types import SimpleNamespace
        super().__init__(SimpleNamespace(budget=plan.budget, job=job), reader)
        self.plan = plan
        self.layout = spans(VALID_UNITS)
        self.output = None

    @torch.no_grad()
    def load(self, config, index, state, block, start, count, device, parts):
        from .quant_block import _context, forward, NAMES
        ids, pos, seg = (torch.from_numpy(a).long() for a in self.plan.read(start,count))
        layout = spans([n for batch in CYCLE for n in batch] if count == PAGES else [1]*count)
        print(f"GSQ · block {index+1} · mixed pages {start+1}–{start+count}/"
              f"{self.plan.budget.windows} · replay {index} layers", flush=True)
        ref, inp = self.embeddings(ids, config)
        ref = replay(self.reader, config, 0, index, ref, pos, seg, layout, device, parts, teacher=True)
        inp = replay(self.reader, config, 0, index, inp, pos, seg, layout, device, parts)
        _, contexts = _context(config, index, state, pos, seg, device, spans=layout)
        original = {k:state[v].to("cpu" if parts > 1 else device) for k,v in NAMES.items() if v in state}
        targets = []
        from .quant_sampling import GIB, device_room
        target_device = (device if ref.is_cuda and device_room(device) > 6*GIB + 2*ref.nbytes
                         else "cpu")
        for s, ctx in zip(layout, contexts, strict=True):
            check_pause()
            targets.append(tuple(y.to(target_device) for y in forward(
                block, view(ref, s).to(device), original, None, *ctx, parts)))
        return [view(inp,s) for s in layout], targets, contexts
