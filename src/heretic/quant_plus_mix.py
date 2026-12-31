# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prefix-stable public data for GSQ+, sensitivity and iterative refinement."""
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


def _cache(cache, key, counts, tokenizer, collect, *, seed=None, web_shards=None, records=None):
    """One expandable cache per source. Persist accepted samples, never raw text."""
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    path = _path(cache, f"mix-{digest}.safetensors")
    pools = {k: [] for k in counts}
    initial = path if path.exists() or seed is None else _path(seed, path.name)
    if initial.exists():
        with safe_open(str(initial), framework="numpy") as f:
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
        if web_shards is not None:
            for _, record in pools[k][:n]:
                if len(record) == 6:
                    web_shards[SHARD] += 1
                elif len(record) == 7 and record[6] in REFINE_SHARDS:
                    web_shards[f"sample/10BT/{record[6]:03d}_00000.parquet"] += 1
                else:
                    raise ValueError("Unrecognized refinement data source")
        if records is not None:
            records[k] = [r[1] for r in pools[k][:n]]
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


# Extra shards under the same immutable FineWeb-Edu revision. The first
# 4,000-window cache can be used as a read-only prefix of a larger pool.
REFINE_SHARDS = {1: 2152222432, 2: 2151796315, 3: 2152437524, 4: 2152338550}


def _refine_web(client, tokenizer, counts, pools, checkpoint):
    from . import disk_guard
    for index, size in REFINE_SHARDS.items():
        if all(len(pools[k]) >= n for k,n in counts.items()):
            return
        remaining = [pools[k] for k,n in counts.items() if len(pools[k]) < n]
        # Shard 0 is the legacy shuffled source. New rows record both the
        # sequential group and the shard so an interrupted download can resume.
        last = (pool[-1][1] if pool else () for pool in remaining)
        start = min((record[6], record[5]) if len(record) > 6 else (1,0) for record in last)
        if index < start[0]:
            continue
        with cal._SequentialShard(client) as source:
            disk_guard.check()
            source.shard_index, source.size = index, size
            source.url = (f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/"
                          f"sample/10BT/{index:03d}_00000.parquet")
            source.limit = 2*size + 2**20
            source.span = 24 << 20
            source.start_group = start[1] if index == start[0] else 0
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


def collect_mix(folder, cache, tokenizer_id, windows, label, *, unique_refine=False, records=None,
                source_order=None):
    from functools import partial
    seed = None
    if unique_refine:
        # Existing GSQ and refinement checkpoints own their original pools.
        # Read matching prefixes but only extend the new refinement cache.
        seed, cache = cache, cache/"refine-v2"
        if cache.resolve() != cache:
            raise ValueError("Invalid refinement cache directory")
        cache.mkdir(exist_ok=True)
    order = schedule(windows) if source_order is None else source_order
    counts = Counter(order)
    if source_order is not None and (len(order) != windows or
                                     set(counts) != (cal.WEB.keys() | sources.CODE.keys() | sources.LANG.keys())):
        raise ValueError("Incomplete calibration source layout")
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
        collect_web = _refine_web if unique_refine else _collect_web
        shards = Counter() if unique_refine else None
        blocks = _cache(cache, web, wanted, tok, partial(collect_web, client, tok, wanted),
                        seed=seed, web_shards=shards, records=records)
        if unique_refine:
            origin[0] = dict(web, shard_windows=dict(shards))
            origin[0].pop("shard")
        for src in sources._sources():
            label = src["name"]
            src.pop("count")
            origin.append(src)
            request = dict(src, count=counts[label])
            if unique_refine:
                request["refine_stream"] = True
            blocks.update(_cache(cache, dict(key, **src), {label: counts[label]}, tok,
                                 partial(_collect_source, client, tok, request), seed=seed, records=records))
    ids = np.empty((len(order), LENGTH), dtype="<i4")
    cursors = Counter()
    for i,label in enumerate(order):
        ids[i] = blocks[label][cursors[label]]
        cursors[label] += 1
    if len({hashlib.sha256(row).digest() for row in ids}) != len(ids):
        raise ValueError("Duplicate GSQ+ windows across calibration sources.")
    return ids, tok, order, key, origin, topics, counts


def _chat_rows(order):
    # Alternate within each language. Split odd leftovers between both formats.
    seen = Counter()
    extra = False
    first = {}
    for label, count in Counter(order).items():
        first[label] = extra if count % 2 else False
        if count % 2:
            extra = not extra
    rows = []
    for i, label in enumerate(order):
        if (seen[label] + first[label]) % 2:
            rows.append(i)
        seen[label] += 1
    return rows


def joint_mix(folder, cache, tokenizer_id, windows, label, *, records=None, raw_seen=None, raw_only=False):
    """Read the shared raw pool without mutating any of the source files."""
    ids, tok, order, _, origin, topics, counts = collect_mix(
        folder, cache, tokenizer_id, windows, label, unique_refine=True, records=records)
    source_hash = cal._digest(ids)
    if raw_seen is not None:
        raw_seen.update(hashlib.sha256(row).digest() for row in ids)
    pos = np.tile(np.arange(LENGTH, dtype="<i4"), (windows, 1))
    seg = np.zeros_like(pos)
    chats = [] if raw_only else _chat_rows(order)
    for i in chats:
        topic = "code" if order[i] in sources.CODE else order[i]
        ids[i], pos[i], seg[i] = cal._chat_window(tok, topic, ids[i])
    if len({hashlib.sha256(row).digest() for row in ids}) != windows:
        raise ValueError("Duplicate packed GSQ calibration windows.")
    digest = hashlib.sha256()
    for a in (ids, pos, seg):
        digest.update(memoryview(a).cast("B"))
    info = dict(tokenizer=tokenizer_id, seed=cal.SEED, sha256=digest.hexdigest(),
                source_sha256=source_hash, sources=origin, languages=dict(counts),
                tokens_per_window=LENGTH, tokens=ids.size, windows=dict(topics),
                web_tokens=sum(counts[k] for k in cal.WEB)*LENGTH,
                fineweb2_tokens=sum(counts[k] for k in sources.LANG)*LENGTH,
                stack_tokens=topics["code"]*LENGTH, local_tokens=0,
                chat_windows=chats, chat_length=cal.CHAT_LENGTH, chat_prefix=cal.CHAT_PREFIX,
                chat_positions=cal.chat_positions(), chat_task="source continuation")
    if raw_only:
        info.update(chat_length=0, chat_prefix="", chat_positions=[], chat_task=None)
    return (ids, pos, seg), info


def prepare_growing(folder, cache, tokenizer_id, budget, job):
    from .quant_plus import GROW_RECIPE
    (ids, pos, seg), info = joint_mix(folder, cache, tokenizer_id, budget.windows,
                                      f"GSQ+ · {budget.percent}%")
    info.update(recipe=GROW_RECIPE, percent=budget.percent, tokens=budget.tokens, steps=budget.steps,
                topic_windows=info["windows"], windows=budget.windows, cohort_windows=COHORT,
                code_windows={k:info["languages"][k] for k in sources.CODE},
                reference_tokens=FULL, calibration_tokens=ids.size, passes=budget.tokens/ids.size)
    if job.state.get("gsq_plus", info) != info:
        raise ValueError("High Quality+ calibration or budget changed. Resume requires the same tokens.")
    if "gsq_plus" not in job.state:
        job.save(gsq_plus=info)
    print(f"GSQ+ · {budget.windows:,} windows · {budget.tokens:,} tokens/block · "
          f"{budget.steps:,} Lion steps", flush=True)
    return Calibration(budget, ids, info, job, pos, seg)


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
