# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixed token budgets, packed continuous contexts and disjoint W4A16 controls."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json

from . import quant_bench_data as data

RECIPE = "qwen4-mixed-rank-v2"
UNIT = 1024
# Number of independent attention contexts of each length (units of 1024).
SHAPE = ((1, 124), (4, 30), (8, 16), (16, 8))
UNITS = sum(n*k for n,k in SHAPE)
LONG_COUNT = 16
PREFIX = (8 << 20, "99c216a31b71bffeeac665027119166ac56267e8d9c9490a3f2561092c7c147b")


def pack(raw, topics, eos):
    """Pack related passages without resetting attention or position at a join.

    Keep source counts per step. Each separator replaces the last token of a
    non-final passage. No validation tokens or repeated training rows are used.
    """
    import numpy as np
    if raw.shape != (UNITS, UNIT) or len(topics) != UNITS:
        raise ValueError("Expected exactly 512,000 tokens per update")
    pools = defaultdict(list)
    # Keep a balanced prefix for the 16-window local Hessian pass. Rotate
    # sources within each length instead of assigning all 16K runs to one.
    for i, topic in enumerate(topics):
        if i<16:
            continue
        pools[topic].append(i)
    by_length = {}
    for width, count in reversed(SHAPE[1:]):
        rows = []
        used = defaultdict(int)
        for _ in range(count):
            eligible = [k for k in pools if len(pools[k])>=width]
            if not eligible:
                raise ValueError("Insufficient same-source calibration passages")
            key = min(eligible,key=lambda k:(used[k],-len(pools[k])))
            used[key] += 1
            pool = pools[key]
            rows.append(pool[:width])
            del pool[:width]
        by_length[width] = rows
    # First 16 rows keep their original interleaved order.
    by_length[1] = [[i] for i in range(16)] + [[i] for i in sorted(i for pool in pools.values() for i in pool)]
    sequence = [i for n,_ in SHAPE for group in by_length[n] for i in group]
    if sorted(sequence) != list(range(UNITS)) or len(by_length[1])!=SHAPE[0][1]:
        raise ValueError("Missing or overlapping refinement windows")
    packed = raw[sequence].copy()
    start = 0
    for width, count in SHAPE:
        end = start + width*count
        packed[start:end].reshape(count, width, UNIT)[:, :-1, -1] = eos
        start = end
    return np.ascontiguousarray(packed)


def mixed(ids, topics, folder, steps):
    import numpy as np
    cfg = json.loads((folder/"config.json").read_bytes())
    eos = cfg.get("text_config",cfg).get("eos_token_id",cfg.get("eos_token_id"))
    if isinstance(eos,list):
        eos = eos[0]
    if not isinstance(eos,int) or eos < 0:
        raise ValueError("Missing Qwen4 passage delimiter")
    result = np.stack([pack(ids[i:i+UNITS], topics[i:i+UNITS], eos)
                       for i in range(0,steps*UNITS,UNITS)])
    if len({hashlib.sha256(row).digest() for row in result.reshape(-1,UNIT)}) != len(ids):
        raise ValueError("Duplicate packed calibration window")
    return result, dict(recipe=RECIPE, packing="same source, EOS boundaries, continuous positions",
                        sequences_per_step={str(n*UNIT):k for n,k in SHAPE}, delimiter=eos,
                        packed_sha256=hashlib.sha256(result).hexdigest())


def group_at(ids, offset, capacity):
    """Do not split a sequence on a checkpoint or a low-memory pass."""
    start = 0
    for width,count in SHAPE:
        end = start+width*count
        if start <= offset < end:
            if (offset-start)%width:
                raise ValueError("Checkpoint inside a packed sequence")
            size = min(end-offset, width*max(1,min(capacity,16)//width))
            return ids[offset:offset+size].reshape(-1, width*UNIT),offset+size
        start = end
    raise ValueError("Invalid mixed-window offset")


def _add_long(render, source, sets, used):
    # Retain the original two 15K documents per suite and add 14 more.
    extension = {split:[] for split in data.SPLITS}
    control = []
    base = {key:sum(r["label"]=="long" for r in rows) for key,rows in sets.items()}
    for index,line in enumerate(source.split(b"\n")[:-1]):
        if not line.strip():
            continue
        record = json.loads(line)
        key = data._group("long",record)
        split = data._side(key)
        group = data._hash(key.encode())
        if group in used:
            continue
        probe = split=="SELECTION" and len(control)<2
        if not probe and base[split]+len(extension[split]) >= LONG_COUNT:
            continue
        ids = data._long_chat(record,render,render.encode,render.tok,length=10240 if probe else 12288)
        if not ids:
            continue
        used.add(group)
        target = control if probe else extension[split]
        target.append(dict(group=group,index=index,source="long",label="long",ids=ids))
        if len(control)==2 and all(base[k]+len(v)==LONG_COUNT for k,v in extension.items()):
            return extension, control
    raise ValueError("Not enough distinct GAO documents for the refinement controls")


def _short_controls(client, cache, render, used, excluded):
    # Independent of selection, reporting, harmless_alpaca and the training mixture.
    for key in ("ko","en","ja","zh","math","science","mbpp","tools"):
        answers = ({r["id"]:r["ground_truth"] for r in data._records(client,cache,"answers")}
                   if key=="tools" else {})
        for i,x in enumerate(data._records(client,cache,key)):
            raw_group = data._group(key,x)
            group = data._hash(raw_group.encode())
            if group in used or data._side(raw_group)!="SELECTION":
                continue
            if key=="tools" and x["function"][0]["name"] not in answers[x["id"]][0]:
                continue
            messages, tools = data._chat(key,x,answers)
            ids = render(messages,tools)
            if 2 <= len(ids) <= UNIT and tuple(ids) not in excluded:
                used.add(group)
                excluded.add(tuple(ids))
                yield dict(group=group,index=i,source=key,label="code" if key=="mbpp" else key,ids=ids)
                break
        else:
            raise ValueError(f"No unused {key} prompt for step validation")


def controls(graph,folder,tokenizer_hash,job):
    """Pin the exact independent probes, including the benchmark exclusions, on resume."""
    from . import quant_portable_bench as bench
    from .project_paths import ROOT
    import httpx

    if getattr(graph,"controls",None) is not None:
        return graph.controls
    vocab = graph.rt.store.entries[graph.rt.head].shape[0]
    sets,hashes = bench._prepare(folder,tokenizer_hash,vocab,job)
    render = bench.Renderer(folder)
    cache = ROOT/"cache"/"quant-benchmark"
    used = {r["group"] for rows in sets.values() for r in rows}
    seen = {tuple(row["ids"]) for rows in sets.values() for row in rows}
    with httpx.Client(follow_redirects=True,timeout=45) as client:
        raw = data._source(client,cache,"long",long_prefix=PREFIX)
        extra, guard = _add_long(render,raw,sets,used)
        guard.extend(_short_controls(client,cache,render,used,seen.copy()))
    groups = {**extra,"guard":guard}
    for rows in groups.values():
        for row in rows:
            ids = tuple(row["ids"])
            if not ids or ids in seen or min(ids)<0 or max(ids)>=vocab:
                raise ValueError("Overlapping or invalid refinement inputs")
            seen.add(ids)
    identity = dict(recipe=RECIPE,base=hashes,gov_prefix_bytes=PREFIX[0],gov_sha256=PREFIX[1],
                    long_per_split=LONG_COUNT,
                    digests={k:data._hash(data._canonical(rows)) for k,rows in groups.items()})
    if job.state.get("w4a16_controls",identity)!=identity:
        raise ValueError("Refinement validation documents changed")
    job.save(w4a16_controls=identity)
    graph.controls = extra,guard
    return graph.controls
