# SPDX-License-Identifier: AGPL-3.0-or-later
"""High Quality+ training budgets and reproducible calibration tokens."""
from __future__ import annotations

import hashlib
import io
import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock

import numpy as np

from .quant_resume import _path

DATASET = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SHARD = "sample/10BT/000_00000.parquet"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{SHARD}"
SIZE = 2_152_819_114
LENGTH, WIDTH, EPOCHS = 1024, 4, 20
BATCH = LENGTH * WIDTH
FULL = 4096 * 4096 * EPOCHS
# A bounded cohort replaces hundreds of GiB of simultaneous BF16 residuals.
COHORT = 128
MIX_RECIPE = "fineweb-stack-proportional-v1"
GROW_RECIPE = "fineweb-stack-grow-v2"
UNIQUE_RECIPE = "fineweb-stack-single-pass-v3"
SEED_WINDOWS = 16_384
JOINT_WINDOWS = {"balanced": 2000, "high": 4000}
_event_lock = Lock()


@contextmanager
def downloading(label):
    """Keep the Ink indicator active across concurrent reads, even on errors."""
    with _event_lock:
        print(f"GSQ-DOWNLOAD + {label}", flush=True)
    try:
        yield
    finally:
        with _event_lock:
            print(f"GSQ-DOWNLOAD - {label}", flush=True)


def parse_percent(value):
    if not re.fullmatch(r"(?:[1-9][0-9]?|100)", str(value)):
        raise ValueError("High Quality+ requires --gsq-percent 1..100 (integer)")
    return int(value)


def _pass(windows, tokens, step, *, repeat=False):
    """Only v2 checkpoints wrap back to the beginning of the pool."""
    left = min(BATCH, tokens - step * BATCH)
    if step < 0 or left <= 0:
        raise IndexError(step)
    row = step * WIDTH
    if repeat:
        row %= windows
    if row >= windows:
        raise ValueError("Insufficient distinct GSQ windows")
    start = row // COHORT * COHORT
    sizes = tuple(min(LENGTH, n) for n in range(left, 0, -LENGTH))
    return start, min(COHORT, windows-start), row-start, sizes


@dataclass(frozen=True)
class SinglePass:
    windows: int
    percent = None

    @property
    def tokens(self):
        return self.windows * LENGTH

    @property
    def steps(self):
        return (self.windows + WIDTH - 1) // WIDTH

    def cohort(self, step):
        return _pass(self.windows, self.tokens, step)


@dataclass(frozen=True)
class Budget:
    percent: int
    legacy: bool = False
    repeat: bool = False

    def __post_init__(self):
        if type(self.percent) is not int or not 1 <= self.percent <= 100:
            raise ValueError("High Quality+ requires 1..100%")

    @property
    def tokens(self):
        if not self.legacy and self.percent == 1:
            return JOINT_WINDOWS["high"] * LENGTH
        return (FULL * self.percent + 50) // 100

    @property
    def steps(self):
        return (self.tokens + BATCH - 1) // BATCH

    @property
    def windows(self):
        if not self.legacy:
            count = (self.tokens + LENGTH - 1) // LENGTH
            return min(SEED_WINDOWS, count) if self.repeat else count
        return ((self.steps + EPOCHS - 1) // EPOCHS) * WIDTH

    def cohort(self, step):
        """Zero-based step -> contiguous group of windows, batch offset, active token counts."""
        if not self.legacy:
            return _pass(self.windows, self.tokens, step, repeat=self.repeat)
        if not 0 <= step < self.steps:
            raise IndexError(step)
        group, local = divmod(step, COHORT // WIDTH * EPOCHS)
        start = group * COHORT
        count = min(self.windows - start, COHORT)
        left = min(BATCH, self.tokens - step * BATCH)
        sizes = tuple(min(LENGTH, n) for n in range(left, 0, -LENGTH))
        return start, count, (local * WIDTH) % count, sizes


class _RemoteShard(io.RawIOBase):
    """Seekable read-only HTTPS ranges. Never fall back to a whole-shard download."""
    url, size = URL, SIZE
    label = "FineWeb-Edu"
    def __init__(self, client):
        self.client = client
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = (0, self.pos, self.size)[whence] + offset
        if not 0 <= pos <= self.size:
            raise ValueError(f"Invalid {self.label} offset")
        self.pos = pos
        return pos

    def read(self, size=-1):
        import httpx

        end = self.size if size < 0 else min(self.pos + size, self.size)
        if self.pos == end:
            return b""
        if end - self.pos > 64 * 2**20:
            raise OSError(f"Unexpected {self.label} range size")
        bounds = f"{self.pos}-{end-1}"
        for attempt in range(3):
            try:
                with self.client.stream("GET", self.url, headers={"Range": "bytes="+bounds,
                                        "Accept-Encoding": "identity"}) as response:
                    if (response.status_code != 206 or
                            response.headers.get("content-range") != f"bytes {bounds}/{self.size}"):
                        raise OSError(f"{self.label} requires HTTP range support ({response.status_code})")
                    data = response.read()
                    if len(data) != end - self.pos:
                        raise OSError(f"Truncated {self.label} range")
                    self.pos = end
                    return data
            except (httpx.HTTPError, OSError) as exc:
                if attempt == 2:
                    raise OSError(f"{self.label} download failed. Check access to huggingface.co, then resume.") from exc
                time.sleep(1 + attempt)


def _texts():
    import httpx
    import pyarrow.parquet as pq

    with httpx.Client(timeout=60, follow_redirects=True) as client, _RemoteShard(client) as source:
        with pq.ParquetFile(source, pre_buffer=False) as table:
            for batch in table.iter_batches(batch_size=32, columns=["text"], use_threads=False):
                yield [s for s in batch.column(0).to_pylist() if s and s.strip()]


def _encode(folder, size):
    from contextlib import closing
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(folder/"tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    eos = tokenizer.token_to_id("<eos>")
    if eos is None:
        raise ValueError("Expected Gemma <eos> in the selected tokenizer")
    tokens = np.empty(size, dtype="<i4")
    used = last = 0
    print(f"GSQ+ · downloading {DATASET} · {size:,} tokens · ODC-By", flush=True)
    with closing(_texts()) as batches:
        for texts in batches:
            for row in tokenizer.encode_batch(texts, add_special_tokens=False):
                ids = row.ids
                if not ids:
                    continue
                ids.append(eos)
                n = min(len(ids), size-used)
                tokens[used:used+n] = ids[:n]
                used += n
                if used == size:
                    return tokens
            if used - last >= 2**19:
                print(f"GSQ+ · FineWeb-Edu · {used:,}/{size:,} tokens", flush=True)
                last = used
    raise ValueError("Insufficient FineWeb-Edu data in pinned shard")


@dataclass
class Calibration:
    budget: Budget | SinglePass
    ids: np.ndarray
    metadata: dict
    job: object = None
    positions: np.ndarray | None = None
    segments: np.ndarray | None = None

    def __post_init__(self):
        if self.ids.shape != (self.budget.windows, LENGTH) or self.ids.dtype != np.int32:
            raise ValueError("Incorrect GSQ+ token cache dimensions")
        if (self.positions is None) != (self.segments is None) or any(
                a is not None and a.shape != self.ids.shape for a in (self.positions, self.segments)):
            raise ValueError("Inconsistent GSQ context dimensions")


def prepare(folder, cache, tokenizer, percent, job):
    recipe = job.state.get("gsq_plus_recipe") if job else None
    budget = Budget(percent, legacy=recipe not in (GROW_RECIPE, UNIQUE_RECIPE),
                    repeat=recipe == GROW_RECIPE)
    size = budget.windows * LENGTH
    # Cache just the token IDs, extending the same file for a larger request.
    # Pin the tokenizer, revision and ordered token digest for deterministic resume.
    if cache.resolve() != cache:
        raise ValueError("Unsafe GSQ+ cache directory")
    cache.mkdir(parents=True, exist_ok=True)
    if recipe == UNIQUE_RECIPE:
        from .quant_plus_unique import prepare_unique
        return prepare_unique(folder, cache, tokenizer, budget, job)
    if recipe == GROW_RECIPE:
        from .quant_plus_mix import prepare_growing
        return prepare_growing(folder, cache, tokenizer, budget, job)
    if recipe is not None:
        if recipe != MIX_RECIPE:
            raise ValueError("Unsupported GSQ+ data recipe")
        from .quant_plus_mix import prepare_mix
        return prepare_mix(folder, cache, tokenizer, budget, job)
    key = hashlib.sha256(f"v1:{tokenizer}:{URL}".encode()).hexdigest()
    path = _path(cache, key+".bin")
    ids = None
    if path.is_file() and 32+size*4 <= path.stat().st_size <= 32+4*FULL//EPOCHS:
        with path.open("rb") as f:
            expected = f.read(32)
            data = f.read()
        if len(data) % 4 == 0 and hashlib.sha256(data).digest() == expected:
            ids = np.frombuffer(data, dtype="<i4", count=size).copy()
            print(f"GSQ+ · FineWeb-Edu · cached {size:,} tokens", flush=True)
    new = ids is None
    if new:
        with downloading("FineWeb-Edu"):
            ids = _encode(folder, size)
    info = dict(percent=percent, tokens=budget.tokens, steps=budget.steps,
                windows=budget.windows, cohort_windows=COHORT, tokens_per_window=LENGTH,
                reference_tokens=FULL, calibration_tokens=size, passes=budget.tokens/size,
                dataset=DATASET, revision=REVISION, shard=SHARD, license="ODC-By",
                tokenizer=tokenizer, sha256=hashlib.sha256(ids).hexdigest())
    if job and job.state.get("gsq_plus", info) != info:
        raise ValueError("High Quality+ calibration or budget changed. Resume requires the same tokens.")
    if new:
        part = _path(cache, path.name+".new")
        with part.open("wb") as f:
            f.write(bytes.fromhex(info["sha256"]))
            f.write(memoryview(ids).cast("B"))
            f.flush()
            os.fsync(f.fileno())
        part.replace(path)
    if job and "gsq_plus" not in job.state:
        job.save(gsq_plus=info)
    print(f"GSQ+ · {percent}% · {budget.tokens:,} tokens/block · {budget.steps:,} Lion steps", flush=True)
    return Calibration(budget, ids.reshape(-1, LENGTH), info, job)


class Cohorts:
    """Recompute the accepted prefix for one group, without an activation archive."""

    def __init__(self, calibration, reader):
        self.calibration = calibration
        self.reader = reader

    def embeddings(self, ids, config):
        import dense31 as d
        import torch

        ids = ids.flatten()
        streams = [torch.empty((len(ids), config.hidden_size), dtype=d.bf) for _ in range(2)]
        order = torch.argsort(ids)
        ordered = ids[order]
        groups, counts = torch.unique_consecutive(ordered // 1024, return_counts=True)
        start = 0
        for group, count in zip(groups.tolist(), counts.tolist(), strict=True):
            offset = group*1024
            span = slice(start, start+count)
            pair = self.reader.pair(d.pre+"embed_tokens.weight", 60,
                                    rows=(offset, min(1024, config.vocab_size-offset)), measure=False)
            for dest, matrix in zip(streams, pair, strict=True):
                dest[order[span]] = matrix[ordered[span]-offset]
            start += count
        scale = torch.tensor(config.hidden_size**.5, dtype=d.bf)
        return tuple(t.mul_(scale).view(-1, LENGTH, config.hidden_size) for t in streams)

    def load(self, config, index, state, block, start, count, device, parts):
        import torch
        import dense31 as d
        from .quant_block import NAMES, Packed, _context, forward
        from .quant_plus_state import check_pause

        if hasattr(self.calibration, "read_batch"):
            tokens, positions, segments = self.calibration.read_batch(start, count)
            pos, seg = (torch.as_tensor(a,dtype=torch.long) for a in (positions,segments))
        elif self.calibration.positions is None:
            tokens = self.calibration.ids[start:start+count]
            pos = torch.arange(LENGTH)[None].expand(count, -1)
            seg = torch.zeros_like(pos)
        else:
            tokens = self.calibration.ids[start:start+count]
            pos, seg = (torch.as_tensor(v[start:start+count], dtype=torch.long)
                        for v in (self.calibration.positions, self.calibration.segments))
        cache = torch.device("cpu") if parts > 1 else device
        ids = torch.from_numpy(tokens).long()
        ref, inp = self.embeddings(ids, config)
        label = "GSQ+" if self.calibration.budget.percent else "GSQ"
        print(f"{label} · block {index+1} · windows {start+1}–{start+count}/"
              f"{self.calibration.budget.windows} · replay {index} layers", flush=True)
        for layer in range(index):
            check_pause()
            weights = d.layerweights(layer, "cpu")
            prev, contexts = _context(config, layer, weights, pos, seg, device)
            keys = d.paths(layer)
            for dest in (ref, inp):
                matrices = {}
                for name, key in NAMES.items():
                    if key not in weights:
                        continue
                    source = weights[key]
                    if dest is inp:
                        t = self.reader.tensors[self.reader.names[keys[key]]]
                        source = Packed.from_tensor(t, source.shape, d.gguf.GGML_QUANT_SIZES).decode()
                    matrices[name] = source.to(cache, dtype=d.bf)
                del source
                for j in range(count):
                    check_pause()
                    dest[j:j+1].copy_(forward(prev, dest[j:j+1].to(device), matrices, None, *contexts[j], parts)[1])
                del matrices
            del prev, contexts, weights
            if (layer+1) % 5 == 0:
                print(f"{label} · block {index+1} · replay {layer+1}/{index}", flush=True)
        _, contexts = _context(config, index, state, pos, seg, device)
        original = {k: state[v].to(cache) for k, v in NAMES.items() if v in state}
        targets = []
        for j in range(count):
            check_pause()
            targets.append(tuple(y.cpu() for y in forward(
                block, ref[j:j+1].to(device), original, None, *contexts[j], parts)))
        return inp, targets, contexts
