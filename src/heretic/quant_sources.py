# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pinned, bounded FineWeb2 and Stack-Edu calibration samples. Never execute code."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import time
from urllib.parse import urlsplit

import httpx
import numpy as np

from .quant_calibration import EXPANDED, LENGTH, SOURCE_VERSION, _LimitedShard, _digest
from .quant_resume import _path
from .quant_plus import downloading

FINEWEB2 = "HuggingFaceFW/fineweb-2"
FW_REV = "af9c13333eb981300149d5ca60a8e9d659b276b9"
STACK = "HuggingFaceTB/stack-edu"
STACK_REV = "eeec5caac5cc3758a18f1d3ba4416837a9ba814c"
BUCKET = "https://softwareheritage.s3.amazonaws.com/content/"
# File sizes also pin the expected HTTP Content-Range responses.
LANG = {
    "kor_Hang": (4844133014, re.compile("[가-힣]")),
    "jpn_Jpan": (4844435070, re.compile("[ぁ-ゖァ-ヺ]")),
    "cmn_Hani": (4841624662, re.compile("[一-鿿]")),
}
# Number of windows in High, number of shards, first shard size, language field.
CODE = {
    "Python": (12, 5, 500150393, "Python"),
    "Cpp": (12, 4, 408155819, "C++"),
    "C": (8, 2, 285895794, "C"),
    "Java": (8, 11, 481093982, "Java"),
    "JavaScript": (8, 3, 429067183, "JavaScript"),
    "CSharp": (6, 3, 410658364, "C#"),
    "Rust": (6, 1, 103158397, "Rust"),
    "TypeScript": (4, 1, 425942502, "TypeScript"),
}
LICENSES = frozenset({"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"})
MAX_BYTES = 49152


def _groups(client, source, columns, limit):
    import pyarrow.parquet as pq
    from .quant_calibration import _SequentialShard
    reader = _SequentialShard if source.get("refine_stream") else _LimitedShard
    with reader(client) as shard:
        shard.label = source["dataset"]
        shard.size = source["bytes"]
        shard.url = ("https://huggingface.co/datasets/" + shard.label + "/resolve/"
                     + source["revision"] + "/" + source["shard"])
        with pq.ParquetFile(shard, pre_buffer=True) as table:
            if source.get("proportional"):
                limit = table.num_row_groups
                shard.limit = (2 if source.get("refine_stream") else 1) * shard.size + 2**20
            stop = table.num_row_groups if limit is None else min(limit, table.num_row_groups)
            for i in range(source.get("start_group", 0), stop):
                group = table.read_row_group(i, columns=columns, use_threads=False)
                yield i, group.to_pylist()


def _tokens(tokenizer, text):
    if not text or any(t in text for t in ("<|turn>", "<|channel>", "<turn|>", "<eos>", "<bos>")):
        return None
    ids = tokenizer.encode(text[:12000], add_special_tokens=False).ids[:LENGTH]
    if len(ids) != LENGTH or len(set(ids)) < 145:
        return None
    if len({tuple(ids[x:x+64]) for x in range(0, LENGTH, 64)}) < 15:
        return None
    return ids


def _language(client, source, tokenizer):
    label = source["name"]
    hosts = {r["host"] for r in source.get("previous", ())}
    seen = set()
    columns = ["text", "url", "language_score"]
    for group, rows in _groups(client, source, columns, 24):
        for index, row in enumerate(rows):
            if (row["language_score"] or 0) < .90:
                continue
            try:
                host = (urlsplit(row["url"] or "").hostname or "").removeprefix("www.")
            except ValueError:
                continue
            if not host or host in hosts or len(row["text"] or "") < 700:
                continue
            ids = _tokens(tokenizer, row["text"])
            if not ids:
                continue
            digest = hashlib.sha256(np.asarray(ids, dtype="<i4")).digest()
            if digest in seen:
                continue
            excerpt = tokenizer.decode(ids, skip_special_tokens=False)
            if len(LANG[label][1].findall(excerpt)) < (140 if label == "jpn_Jpan" else 300):
                continue
            seen.add(digest)
            hosts.add(host)
            yield ids, dict(group=group, row=index, host=host, score=row["language_score"])


def _allowed(row, language):
    detected = row["detected_licenses"]
    return (row["language"] == language and row["license_type"] == "permissive"
            and bool(detected) and set(detected) <= LICENSES
            and row["src_encoding"] == "UTF-8" and (row["score"] or 0) >= 3
            and 3800 <= (row["length_bytes"] or 0) <= MAX_BYTES
            and bool(re.fullmatch("[0-9a-f]{40}", row["blob_id"] or ""))
            and bool(row["repo_name"]) and bool(row["path"])
            and not re.search(r"(?i)(?:^|/)(?:vendor|dist|generated|node_modules|third_party)/|\.min\.",row["path"]))


def _decode_blob(packed, row):
    # Stack-Edu blob_id is the SHA-1 of the uncompressed bytes.
    with gzip.GzipFile(fileobj=io.BytesIO(packed)) as f:
        raw = f.read(MAX_BYTES+1)
    if len(raw) > MAX_BYTES or hashlib.sha1(raw).hexdigest() != row["blob_id"]:
        raise ValueError("Stack-Edu content exceeds limit or has an invalid digest.")
    # Some catalog rows report an edited text length even though the
    # archive hash matches. Do not include these files in calibration.
    if len(raw) != row["length_bytes"]:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _blob(client, row):
    for attempt in range(3):
        try:
            with client.stream("GET", BUCKET + row["blob_id"], headers={"Accept-Encoding":"identity"}) as r:
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                packed = bytearray()
                for chunk in r.iter_raw(8192):
                    packed.extend(chunk)
                    if len(packed) > 2*MAX_BYTES:
                        raise ValueError("Oversized Stack-Edu response.")
            return _decode_blob(packed, row)
        except httpx.HTTPError as exc:
            if attempt == 2 or (isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500):
                raise OSError("Cannot download Stack-Edu content from Software Heritage.") from exc
            time.sleep(1 + attempt)


def _code(client, source, tokenizer):
    repos = {r["repo_name"] for r in source.get("previous", ())}
    seen = {r["blob_id"] for r in source.get("previous", ())}
    tried = 0
    language = CODE[source["name"]][3]
    # A sparse language may need more than 32 row groups for 32 windows.
    # Stream in the original order until the caller has its quota. The range
    # byte limit and the separate blob request budget still bound downloads.
    for group, rows in _groups(client, source, None, None):
        if group and group % 32 == 0 and not source.get("proportional"):
            print(f"GSQ · {language} · {len(repos)}/{source['count']} windows · "
                  f"scanning beyond row group {group}", flush=True)
        eligible = [(i, r) for i, r in enumerate(rows) if _allowed(r, language)]
        for index, row in sorted(eligible, key=lambda item: -item[1]["score"]):
            if row["repo_name"] in repos or row["blob_id"] in seen:
                continue
            if tried >= source["count"]*5:
                return
            tried += 1
            seen.add(row["blob_id"])
            text = _blob(client, row)
            if not text or "\x00" in text or re.search(
                    r"(?i)automatically generated|do not edit|all rights reserved.{0,32}proprietary", text[:2500]):
                continue
            ids = _tokens(tokenizer, text)
            if not ids:
                continue
            excerpt = tokenizer.decode(ids, skip_special_tokens=False)
            if excerpt.count("\n") < 12 or len(re.findall(r"[\(\){}=:;]",excerpt)) < 16:
                continue
            repos.add(row["repo_name"])
            yield ids, dict(row, group=group, row=index, sha256=hashlib.sha256(text.encode()).hexdigest())


def _sources():
    for label in LANG:
        yield dict(dataset=FINEWEB2, revision=FW_REV, name=label, bytes=LANG[label][0],
                   shard=f"data/{label}/train/000_00000.parquet", count=EXPANDED[label],
                   license="ODC-By-1.0", terms="https://commoncrawl.org/terms-of-use")
    for name, (count, parts, size, _) in CODE.items():
        yield dict(dataset=STACK, revision=STACK_REV, name=name, bytes=size, count=count,
                   shard=f"{name}/train-00000-of-{parts:05d}.parquet", licenses=sorted(LICENSES),
                   terms="https://huggingface.co/datasets/bigcode/the-stack-v2", content=BUCKET)


def _cached(source, client, cache, tokenizer, tokenizer_id):
    from contextlib import closing
    from safetensors import safe_open
    from safetensors.numpy import save_file
    key = dict(source, recipe=SOURCE_VERSION, tokenizer=tokenizer_id, length=LENGTH)
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    label, count = source["name"], source["count"]
    path = _path(cache, f"mixed-{label}-{digest}.safetensors")
    if not path.exists():
        print(f"GSQ · {source['dataset']} · {label} · sampling {count} windows", flush=True)
        sample = _language if label in LANG else _code
        records, windows = [], []
        with downloading(label), closing(sample(client, source, tokenizer)) as it:
            for ids, record in it:
                windows.append(ids)
                records.append(record)
                if len(windows) == count:
                    break
        if len(windows) != count:
            raise ValueError(f"{label}: collected {len(windows)}/{count} eligible windows. Resume to retry.")
        ids = np.asarray(windows, dtype="<i4")
        info = dict(key, documents=records, sha256=_digest(ids))
        tmp = _path(cache, path.name + ".new")
        save_file({"ids":ids}, str(tmp), metadata={"info":json.dumps(info, separators=(",",":"))})
        with tmp.open("r+b") as f:
            os.fsync(f.fileno())
        tmp.replace(path)
    with safe_open(str(path), framework="numpy") as f:
        info = json.loads(f.metadata()["info"])
        ids = f.get_tensor("ids").copy()
    if (any(info.get(k) != v for k,v in key.items()) or ids.dtype != np.dtype("<i4")
            or ids.shape != (count, LENGTH) or _digest(ids) != info["sha256"]
            or ids.min() < 0 or ids.max() >= tokenizer.get_vocab_size()
            or len(info["documents"]) != count or len({row.tobytes() for row in ids}) != count
            or (label in CODE and not all(_allowed(r, CODE[label][3]) for r in info["documents"]))):
        raise ValueError(f"Invalid {label} calibration cache.")
    print(f"GSQ · {label} · {ids.size:,} cached tokens", flush=True)
    return ids, info


def public_windows(tokenizer, tokenizer_id, cache, balanced, *, sensitivity=False, aligned=False):
    from concurrent.futures import ThreadPoolExecutor
    groups, metadata = {}, {}
    code = []
    sources = list(_sources())
    if sensitivity and aligned:
        from .quant_calibration import FAST_MIX, LAYOUTS
        counts = LAYOUTS[FAST_MIX]
        sources = [dict(s, count=counts[s["name"]] if s["name"] in LANG else
                        s["count"] * counts["code"] // EXPANDED["code"]) for s in sources]
    elif sensitivity:
        sources = [dict(s, count=s["count"] * 2) for s in sources]
    elif aligned:
        # Reuse the 128 code windows already cached by sensitivity measurement.
        sources = [dict(s, count=102 if s["name"] == "kor_Hang" else
                        s["count"] * (2 if s["name"] in CODE else 1)) for s in sources]
    with httpx.Client(timeout=60, follow_redirects=True) as client, ThreadPoolExecutor(3) as pool:
        def load(source):
            return _cached(source, client, cache, tokenizer, tokenizer_id)
        for source, (ids, info) in zip(sources, pool.map(load, sources), strict=True):
            label = source["name"]
            n = len(ids)//2 if balanced else len(ids)
            ids = ids[:n]
            metadata[label] = dict(info, count=n, documents=info["documents"][:n], sha256=_digest(ids))
            if label in LANG:
                groups[label] = ids
            else:
                code.append(ids)
    groups["code"] = np.concatenate(code)
    return groups, metadata
