# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prefix-stable, quota-based sampling for newly started GSQ+ jobs."""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from contextlib import closing

import httpx
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from tokenizers import Tokenizer

from . import quant_calibration as cal
from . import quant_sources as sources
from .quant_plus import (COHORT, DATASET, FULL, LENGTH, MIX_RECIPE, REVISION, SHARD,
                         Calibration, downloading)
from .quant_resume import _path


def _cycle(weights):
    # Largest running deficit, with a stable tie-break. An integral period
    # ends at exactly the original counts, including the two half-window ties.
    total = sum(weights.values())
    used = Counter()
    order = []
    for n in range(1, total+1):
        key = max(weights, key=lambda k: n*weights[k] - total*used[k])
        used[key] += 1
        order.append(key)
    return order


def schedule(windows):
    topics = _cycle(cal.LAYOUTS[cal.ALIGNED])
    code = _cycle({k: v[0] for k, v in sources.CODE.items()})
    rows = []
    i = 0
    for n in range(windows):
        label = topics[n % len(topics)]
        if label == "code":
            label = code[i % len(code)]
            i += 1
        rows.append(label)
    return rows


def _cache(cache, key, counts, tokenizer, collect):
    """One expandable cache per source. Persist accepted samples, never raw text."""
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    path = _path(cache, f"mix-{digest}.safetensors")
    pools = {k: [] for k in counts}
    if path.exists():
        with safe_open(str(path), framework="numpy") as f:
            info = json.loads(f.metadata()["info"])
            if info["key"] != key or set(f.keys()) != set(counts):
                raise ValueError("Wrong GSQ+ calibration source.")
            for k in counts:
                ids, docs = f.get_tensor(k).copy(), info["documents"][k]
                if (ids.dtype != np.dtype("<i4") or ids.shape != (len(docs), LENGTH)
                        or cal._digest(ids) != info["digests"][k]
                        or (ids.size and (ids.min() < 0 or ids.max() >= tokenizer.get_vocab_size()))
                        or (k in sources.CODE and not all(sources._allowed(d, sources.CODE[k][3]) for d in docs))):
                    raise ValueError(f"Invalid GSQ+ calibration cache for {k}")
                pools[k] = list(zip(ids, docs, strict=True))

    def size():
        return sum(map(len, pools.values()))

    written = size()
    def checkpoint(pools, *, force=False):
        nonlocal written
        n = size()
        if n == written or (not force and n-written < (512 if len(pools)>1 else 64)):
            return
        blocks = {k: np.asarray([r[0] for r in v], dtype="<i4").reshape(-1, LENGTH)
                  for k, v in pools.items()}
        info = dict(key=key, documents={k: [r[1] for r in v] for k,v in pools.items()},
                    digests={k: cal._digest(v) for k,v in blocks.items()})
        tmp = _path(cache, path.name+".new")
        save_file(blocks, str(tmp), metadata={"info":json.dumps(info, separators=(",",":"))})
        with tmp.open("r+b") as f:
            os.fsync(f.fileno())
        tmp.replace(path)
        written = n
        print(f"GSQ+ · {key['name']} · {n:,}/{sum(counts.values()):,} windows", flush=True)

    if any(len(pools[k]) < n for k,n in counts.items()):
        with downloading(key["name"]):
            try:
                collect(pools, checkpoint)
            finally:
                checkpoint(pools, force=True)
    result = {}
    for k,n in counts.items():
        if len(pools[k]) < n:
            raise ValueError(f"GSQ+ · {k} · {len(pools[k])}/{n} eligible windows. Resume to retry.")
        result[k] = np.stack([r[0] for r in pools[k][:n]])
    return result


def _collect_web(client, tokenizer, counts, pools, checkpoint):
    with cal._LimitedShard(client) as source:
        source.limit = source.size + 2**20
        # Revisit the last partially consumed group for each missing topic.
        source.start_group = min(pool[-1][1][-1] if pool else 0
                                 for k,pool in pools.items() if len(pool) < counts[k])
        source.stop_group = None
        cal._select(tokenizer, source, counts, pools=pools, checkpoint=checkpoint)


def _collect_source(client, tokenizer, source, pools, checkpoint):
    label, goal = source["name"], source["count"]
    rows = pools[label]
    previous = [r[1] for r in rows]
    request = dict(source, previous=previous, proportional=True,
                   start_group=previous[-1]["group"] if previous else 0)
    sample = sources._language if label in sources.LANG else sources._code
    seen = {hashlib.sha256(ids).digest() for ids,_ in rows}
    with closing(sample(client, request, tokenizer)) as samples:
        for ids, doc in samples:
            ids = np.asarray(ids, dtype="<i4")
            digest = hashlib.sha256(ids).digest()
            if digest in seen:
                continue
            seen.add(digest)
            rows.append((ids, doc))
            checkpoint(pools)
            if len(rows) == goal:
                return


def collect_mix(folder, cache, tokenizer_id, windows, label):
    from functools import partial
    order = schedule(windows)
    counts = Counter(order)
    topics = Counter("code" if label in sources.CODE else label for label in order)
    key = dict(recipe=MIX_RECIPE, tokenizer=tokenizer_id, length=LENGTH)
    web = dict(key, name="FineWeb-Edu", dataset=DATASET, revision=REVISION,
               shard=SHARD, license="ODC-By", seed=cal.SEED, topics="keyword heuristic")
    origin = [web]
    print(f"{label} · {windows:,} windows · " +
          " · ".join(f"{k} {n}" for k,n in topics.items()), flush=True)
    tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        wanted = {k: counts[k] for k in cal.WEB}
        blocks = _cache(cache, web, wanted, tok, partial(_collect_web, client, tok, wanted))
        for src in sources._sources():
            label = src["name"]
            src.pop("count")
            origin.append(src)
            request = dict(src, count=counts[label])
            blocks.update(_cache(cache, dict(key, **src), {label: counts[label]}, tok,
                                 partial(_collect_source, client, tok, request)))
    ids = np.empty((len(order), LENGTH), dtype="<i4")
    cursors = Counter()
    for i,label in enumerate(order):
        ids[i] = blocks[label][cursors[label]]
        cursors[label] += 1
    if len({hashlib.sha256(row).digest() for row in ids}) != len(ids):
        raise ValueError("Duplicate GSQ+ windows across calibration sources.")
    return ids, tok, order, key, origin, topics, counts


def prepare_mix(folder, cache, tokenizer_id, budget, job):
    ids, _, _, key, origin, topics, counts = collect_mix(
        folder, cache, tokenizer_id, budget.windows, f"GSQ+ · {budget.percent}%")
    info = dict(key, percent=budget.percent, tokens=budget.tokens, steps=budget.steps,
                windows=budget.windows, cohort_windows=COHORT, tokens_per_window=LENGTH,
                reference_tokens=FULL, calibration_tokens=ids.size, passes=budget.tokens/ids.size,
                sources=origin, topic_windows=dict(topics), code_windows={k:counts[k] for k in sources.CODE},
                sha256=cal._digest(ids))
    if job.state.get("gsq_plus", info) != info:
        raise ValueError("High Quality+ calibration or budget changed. Resume requires the same tokens.")
    if "gsq_plus" not in job.state:
        job.save(gsq_plus=info)
    print(f"GSQ+ · {ids.size:,} calibrated tokens · {budget.tokens:,} tokens/block · "
          f"{budget.steps:,} Lion steps", flush=True)
    return Calibration(budget, ids, info, job)
