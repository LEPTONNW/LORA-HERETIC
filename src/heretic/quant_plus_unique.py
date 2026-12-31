# SPDX-License-Identifier: AGPL-3.0-or-later
"""Single-pass GSQ+ calibration. The common prefix stays in the original cache."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass

import httpx
import numpy as np
from tokenizers import Tokenizer

from . import disk_guard, quant_calibration as cal, quant_plus_mix as mix, quant_sources as sources
from .quant_plus import (COHORT, DATASET, FULL, LENGTH, REVISION, SEED_WINDOWS,
                         UNIQUE_RECIPE, Budget, downloading)
from .quant_resume import _path


def _catalog(client, dataset, revision, directory):
    """Read only the immutable dataset directory, never a moving branch."""
    url = f"https://huggingface.co/api/datasets/{dataset}/tree/{revision}/{directory}"
    reply = client.get(url)
    reply.raise_for_status()
    shards = []
    for entry in reply.json():
        name = entry["path"]
        if (entry["type"] == "file" and type(entry["size"]) is int and entry["size"] > 0
                and re.fullmatch(re.escape(directory) + r"/(?:\d+_\d+|train-\d+-of-\d+)\.parquet", name)):
            shards.append((name,entry["size"]))
    if not shards or reply.links.get("next"):
        raise ValueError(f"Incomplete source catalog for {dataset}/{directory}")
    return sorted(shards)


def _source_shards(client, src):
    yield src["shard"], src["bytes"]
    for name, size in _catalog(client, src["dataset"], src["revision"], src["shard"].rsplit("/",1)[0]):
        if name != src["shard"]:
            yield name, size


def _web_shards(client):
    for subset in ("10BT","100BT","350BT"):
        for name, size in _catalog(client, DATASET, REVISION, "sample/"+subset):
            # Shards 0–4 belong to the initial pool. Avoid a second scan of those files.
            if subset == "10BT" and int(name.split("/")[-1].split("_")[0]) <= max(mix.REFINE_SHARDS):
                continue
            yield name,size


def _checked(row, expected):
    if len(row) != LENGTH*4 or hashlib.sha256(row).digest() != expected:
        raise ValueError("Damaged single-pass GSQ+ window")
    return np.frombuffer(row, dtype="<i4")


@dataclass
class PagedCalibration:
    budget: Budget
    metadata: dict
    job: object
    prefix: tuple
    path: object

    def read_batch(self, start, count):
        if not (0 <= start < start+count <= self.budget.windows and count <= COHORT):
            raise IndexError("Invalid GSQ+ cohort")
        if start+count <= len(self.prefix[0]):
            return tuple(a[start:start+count] for a in self.prefix)
        # A prepared job only reads committed rows, in the original token order.
        ids = np.empty((count,LENGTH),dtype="<i4")
        pos = np.tile(np.arange(LENGTH,dtype="<i4"), (count,1))
        seg = np.zeros_like(pos)
        offset = max(0,len(self.prefix[0])-start)
        for dest,source in zip((ids,pos,seg),self.prefix,strict=True):
            dest[:offset] = source[start:start+offset]
        with closing(sqlite3.connect(self.path.as_uri()+"?mode=ro",uri=True)) as db:
            cursor = db.execute("SELECT slot,chat,packed,digest FROM windows WHERE slot>=? AND slot<? ORDER BY slot",
                                (start+offset,start+count))
            for slot, chat, packed, digest in cursor:
                if slot != start+offset or chat not in (0,1):
                    raise ValueError("Invalid GSQ+ window sequence")
                ids[offset] = _checked(packed,digest)
                if chat:
                    seg[offset] = pos[offset]//cal.CHAT_LENGTH
                    pos[offset] %= cal.CHAT_LENGTH
                offset += 1
        if offset != count:
            raise ValueError("Incomplete GSQ+ cohort")
        return ids, pos, seg


class _Store:
    """Persist one immutable packed window per scheduled slot, in small transactions."""
    def __init__(self, db, order, tok, raw_seen, prefix, seed, *, raw_only=False):
        self.raw_only = raw_only
        self.db, self.order, self.tok, self.seed = db, order, tok, seed
        self.raw = raw_seen
        self.packed = {hashlib.sha256(row).digest() for row in prefix[0]}
        self.slots = defaultdict(list)
        for i in range(len(prefix[0]),len(order)):
            self.slots[order[i]].append(i)
        self.done = Counter()
        self.shards = Counter()
        self.pending = 0
        self.prefix = len(prefix[0])
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("""CREATE TABLE IF NOT EXISTS windows(
            slot INTEGER PRIMARY KEY, label TEXT, raw BLOB, digest BLOB, chat INTEGER,
            shard TEXT, grp INTEGER, doc TEXT, packed BLOB)""")
        db.execute("CREATE INDEX IF NOT EXISTS by_source ON windows(label,slot)")
        db.commit()
        for slot,label,raw,digest,chat,shard in db.execute(
                "SELECT slot,label,raw,digest,chat,shard FROM windows WHERE slot<? ORDER BY slot",(len(order),)):
            if (label not in self.slots or not self.left(label) or slot != self.next_slot(label)
                    or raw in self.raw or digest in self.packed or len(raw)!=32 or len(digest)!=32
                    or chat != (0 if self.raw_only else self.done[label]%2)):
                raise ValueError("Invalid cached GSQ+ slot or duplicate training window")
            self.done[label] += 1
            self.raw.add(raw)
            self.packed.add(digest)
            self.shards[shard] += 1

    def next_slot(self, label):
        return self.slots[label][self.done[label]]

    def left(self, label):
        return len(self.slots[label])-self.done[label]

    def previous(self, label):
        return self.db.execute("SELECT shard,grp FROM windows WHERE label=? ORDER BY slot DESC LIMIT 1",
                               (label,)).fetchone()

    def add(self, label, ids, shard, group, doc):
        if not self.left(label):
            return False
        ids = np.asarray(ids,dtype="<i4")
        if ids.shape != (LENGTH,):
            raise ValueError("Invalid public window length")
        raw = hashlib.sha256(ids).digest()
        if raw in self.raw:
            return False
        # The 16,384-window prefix has an even count in every language.
        # The format of any suffix slot is independent of the chosen percentage.
        chat = 0 if self.raw_only else self.done[label]%2
        if chat:
            topic = "code" if label in sources.CODE else label
            ids = np.asarray(cal._chat_window(self.tok,topic,ids)[0],dtype="<i4")
        digest = hashlib.sha256(ids).digest()
        if digest in self.packed:
            return False
        self.db.execute("INSERT INTO windows VALUES (?,?,?,?,?,?,?,?,?)",
                        (self.next_slot(label),label,raw,digest,chat,shard,group,
                         json.dumps(doc,separators=(",",":")),ids.tobytes()))
        self.raw.add(raw)
        self.packed.add(digest)
        self.done[label] += 1
        self.shards[shard] += 1
        self.pending += 1
        if self.pending >= 64:
            self.commit()
        return True

    def commit(self):
        if self.pending:
            self.db.commit()
            self.pending = 0
            print(f"GSQ+ · {self.prefix + sum(self.done.values()):,}/{len(self.order):,} distinct windows",flush=True)
            disk_guard.check()

    def verify(self):
        """A smaller resumed job hashes its own prefix only, even after later growth."""
        fingerprint = hashlib.sha256()
        expected = self.prefix
        for slot,label,raw,digest,chat,shard,doc,packed in self.db.execute(
                "SELECT slot,label,raw,digest,chat,shard,doc,packed FROM windows WHERE slot<? ORDER BY slot",
                (len(self.order),)):
            if slot != expected or label != self.order[slot]:
                raise ValueError("Incomplete GSQ+ source schedule")
            _checked(packed,digest)
            if label in sources.CODE and not sources._allowed(json.loads(doc),sources.CODE[label][3]):
                raise ValueError("Invalid cached Stack-Edu license or language")
            fingerprint.update(raw + digest + bytes([chat]) + shard.encode())
            expected += 1
        if expected != len(self.order):
            missing = {k:self.left(k) for k in self.slots if self.left(k)}
            raise ValueError(f"GSQ+ · insufficient distinct public windows {missing}. Resume after checking sources.")
        return fingerprint.hexdigest()


def _web(client, store):
    if not any(store.left(k) for k in cal.WEB):
        return
    # Topics can reach their quotas in different shards. Resume each one
    # from its own last group, including the partially consumed group.
    with downloading("FineWeb-Edu"):
        cursor = {k:store.previous(k) for k in cal.WEB}
        for index,(name,size) in enumerate(_web_shards(client)):
            if not any(store.left(k) for k in cal.WEB):
                return
            for k, prev in cursor.items():
                if prev and prev[0] == name:
                    cursor[k] = (None,prev[1])
            counts = {k:store.left(k) if not cursor[k] or cursor[k][0] is None else 0 for k in cal.WEB}
            if not any(counts.values()):
                continue
            start = min(cursor[k][1] if cursor[k] else 0 for k,n in counts.items() if n)
            for k,n in counts.items():
                if n:
                    cursor[k] = None
            disk_guard.check()
            with cal._SequentialShard(client) as src:
                src.size, src.shard_index = size, index
                src.url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
                src.limit, src.span = 2*size+2**20, 24<<20
                src.start_group, src.stop_group = start, None
                def accept(k, ids, doc):
                    return store.add(k,ids,name,doc[0],doc)
                print(f"GSQ+ · FineWeb-Edu · {name} · group {start}", flush=True)
                cal._select(store.tok,src,counts,checkpoint=lambda _:None,accept=accept)
            store.commit()
        missing = {k:store.left(k) for k in cal.WEB if store.left(k)}
        if missing:
            raise ValueError(f"GSQ+ · FineWeb-Edu · missing distinct windows {missing}. "
                             "Collected data retained for resume.")


def _other(client, store, source):
    label = source["name"]
    if not store.left(label):
        return
    sample = sources._language if label in sources.LANG else sources._code
    last = store.previous(label)
    with downloading(label):
        for name,size in _source_shards(client,source):
            if last and last[0] != name:
                continue
            disk_guard.check()
            previous = list(store.seed[label]) if name == source["shard"] else []
            previous.extend(json.loads(doc) for (doc,) in store.db.execute(
                "SELECT doc FROM windows WHERE label=? AND shard=?",(label,name)))
            start = last[1] if last else (previous[-1]["group"] if previous else 0)
            last = None
            request = dict(source,shard=name,bytes=size,previous=previous,
                           count=store.left(label)+len(previous),start_group=start,
                           refine_stream=True,proportional=True)
            print(f"GSQ+ · {label} · {name} · group {start}",flush=True)
            with closing(sample(client, request, store.tok)) as it:
                for ids, doc in it:
                    store.add(label,ids,name,doc["group"],doc)
                    if not store.left(label):
                        store.commit()
                        return
            store.commit()
        if store.left(label):
            raise ValueError(f"GSQ+ · {label} · missing {store.left(label):,} distinct windows. "
                             "Collected data retained for resume.")


def prepare_unique(folder, cache, tokenizer_id, budget, job, *, validation_only=False, raw_only=False):
    total = budget.windows
    seed, raw = {}, set()
    prefix, info = mix.joint_mix(folder,cache,tokenizer_id,min(SEED_WINDOWS,total),
                                 f"GSQ+ · {budget.percent}%",records=seed,raw_seen=raw,
                                 **({"raw_only":True} if raw_only else {}))
    path = None
    if total > SEED_WINDOWS:
        order = mix.schedule(total)
        key = hashlib.sha256(json.dumps([UNIQUE_RECIPE,tokenizer_id,info["sha256"],
                                          REVISION,sources.FW_REV,sources.STACK_REV]).encode()).hexdigest()
        path = _path(cache, f"unique-{key}.sqlite3")
        tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        disk_guard.check(cache)
        print(f"GSQ+ · {budget.percent}% · required {total:,} distinct windows · checking cache",flush=True)
        with closing(sqlite3.connect(path)) as db:
            store = _Store(db,order,tok,raw,prefix,seed, raw_only=raw_only)
            print(f"GSQ+ · {store.prefix+sum(store.done.values()):,}/{total:,} cached windows",flush=True)
            try:
                if any(store.left(k) for k in store.slots):
                    with httpx.Client(timeout=90, follow_redirects=True) as client:
                        _web(client,store)
                        for src in sources._sources():
                            _other(client,store,src)
            finally:
                store.commit()
            tail = store.verify()
            info["additional_shards"] = dict(store.shards)
        counts = Counter(order)
        topics = Counter("code" if k in sources.CODE else k for k in order)
        info.update(seed_sha256=info.pop("sha256"),seed_source_sha256=info.pop("source_sha256"),
                    extension_sha256=tail, languages=dict(counts), windows=dict(topics),
                    web_tokens=sum(counts[k] for k in cal.WEB)*LENGTH,
                    fineweb2_tokens=sum(counts[k] for k in sources.LANG)*LENGTH,
                    stack_tokens=topics["code"]*LENGTH)
        info["sha256"] = hashlib.sha256((info["seed_sha256"]+tail).encode()).hexdigest()
        info["chat_window_count"] = 0 if raw_only else sum(c//2 for c in counts.values())
        info.pop("chat_windows")
    info.update(recipe=UNIQUE_RECIPE,percent=budget.percent,tokens=budget.tokens,steps=budget.steps,
                topic_windows=info["windows"], windows=total, cohort_windows=COHORT,
                code_windows={k:info["languages"][k] for k in sources.CODE},
                reference_tokens=FULL,calibration_tokens=total*LENGTH,passes=1,
                unique_train_tokens=budget.tokens,last_window_tokens=(budget.tokens-1)%LENGTH+1)
    if validation_only:
        # A longer prefix verifies both the original training slots and the
        # disjoint development tail. Do not change the job's training budget.
        return PagedCalibration(budget,info,job,prefix,path)
    if job.state.get("gsq_plus",info) != info:
        raise ValueError("GSQ+ calibration changed. Resume requires the original training windows.")
    if "gsq_plus" not in job.state:
        job.save(gsq_plus=info)
    print(f"GSQ+ · {total:,} distinct windows · {budget.tokens:,} tokens/block · "
          f"{budget.steps:,} Lion steps · one pass",flush=True)
    return PagedCalibration(budget,info,job,prefix,path)
