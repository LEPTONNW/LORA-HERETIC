# SPDX-License-Identifier: AGPL-3.0-or-later
"""Re-score sparse stage-06 assignments against their own stage-05 parent."""
from __future__ import annotations

import hashlib
import math
import shutil
import tempfile
from collections import Counter, defaultdict

import numpy as np
import torch

from .quant_bench_data import QUOTAS, VERSION as BENCHMARK, _canonical, _subset
from .quant_kl_candidates import propose, validate

VERSION = "paired-selection-v1"
TARGETS = (13_497, 40_006)


def _digest(data):
    return hashlib.sha256(_canonical(data)).hexdigest()


def enabled(job):
    """Old CPU-only and unbound jobs keep their original evaluation protocol."""
    if not job or not getattr(job, "benchmark", None):
        return False
    s = job.state
    return bool(s.get("benchmark_recipe") == BENCHMARK and s.get("benchmark_hashes")
                and s.get("identity") and s.get("digest") and torch.cuda.is_available())


def panels(rows):
    """Pick complete chats, except for the first long prefix. Never split a group.

    The 128k suite contains two 15k long documents. Hold one intact for
    confirmation and use the beginning of the other in the cheaper screen.
    Alternate questions, translations and repeated APIs share a group id.
    """
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)
    if set(by_label) != set(QUOTAS):
        raise ValueError("Missing or unknown KL selection domain")
    # A stable group ordering is independent of model outputs and optimizer scores.
    for label, pool in by_label.items():
        pool.sort(key=lambda r: _digest([VERSION, label, r["group"], r.get("index")]))
    owner = {}
    buckets = [defaultdict(list), defaultdict(list)]
    # Reserve a distinct document per label on both sides before filling quotas.
    for label in sorted(by_label, key=lambda k: len(by_label[k])):
        for side, bucket in enumerate(buckets):
            row = next((r for r in by_label[label] if owner.get(r["group"], side) == side), None)
            if row is None:
                raise ValueError(f"Insufficient independent selection groups for {label}")
            owner[row["group"]] = side
            bucket[label].append(row)
    out = []
    for side, bucket in enumerate(buckets):
        long = bucket["long"][0]
        if side == 0 and len(long["ids"]) > 4097:
            bucket["long"][0] = dict(long, ids=long["ids"][:4097])
        remaining = TARGETS[side] - len(bucket["long"][0]["ids"]) + 1
        for label, quota in QUOTAS.items():
            if label == "long":
                continue
            target = round(remaining * quota / (sum(QUOTAS.values()) - QUOTAS["long"]))
            first = bucket[label][0]
            left = target - (len(first["ids"]) - 1)
            for row in by_label[label]:
                size = len(row["ids"]) - 1
                if row is first or owner.get(row["group"], side) != side or size > left:
                    continue
                owner[row["group"]] = side
                bucket[label].append(row)
                left -= size
        # Redistribute unfilled quotas using only whole documents. Each
        # document contributes one fewer scored position than its token count.
        picked = {id(r) for subset in bucket.values() for r in subset}
        gap = TARGETS[side] - sum(len(r["ids"])-1 for subset in bucket.values() for r in subset)
        if gap > 1:
            spare = (dict(ids=range(len(r["ids"])-1), row=r)
                     for label in QUOTAS if label != "long" for r in by_label[label]
                     if id(r) not in picked and owner.get(r["group"], side) == side)
            try:
                extra = _subset(spare, gap)
            except ValueError:
                # Some corpora do not have an exact fill. Keep the achieved
                # sample size rather than trimming an answer or a tool call.
                extra = []
            for item in extra:
                row = item["row"]
                owner[row["group"]] = side
                bucket[row["label"]].append(row)
        out.append([r for label in QUOTAS for r in bucket[label]])
    return tuple(out)


def _valid(m, positions):
    if not isinstance(m, dict) or positions <= 0:
        return False
    hits = m.get("top1_matches")
    kl = m.get("kl_divergence")
    rate = m.get("top1_agreement_pct")
    return (m.get("positions") == positions and type(hits) is int and 0 <= hits <= positions
            and type(kl) in (float, int) and math.isfinite(kl) and kl >= 0
            and type(rate) in (float, int) and abs(rate-100*hits/positions) < 1e-8)


def better(m, base):
    kl, hits = m["kl_divergence"], m["top1_matches"]
    return (m["positions"] == base["positions"] and kl <= base["kl_divergence"]
            and hits >= base["top1_matches"]
            and (kl < base["kl_divergence"] or hits > base["top1_matches"]))


def _rank(tag, scores, plans):
    m = scores[tag]
    kl = m["kl_divergence"]
    return (not better(m, scores["parent"]), kl, -m["top1_matches"], len(plans[tag]), tag)


def shortlist(plans, scores, current, groups, sizes):
    """Recheck the top three, plus a union of independently improving groups."""
    order = sorted((tag for tag in plans if tag != "parent"),
                   key=lambda tag: _rank(tag, scores, plans))
    choices = {"parent": {}, **{tag: plans[tag] for tag in order[:3]}}
    winners = {}
    for tag in order:
        if not better(scores[tag], scores["parent"]):
            continue
        labels = {groups[k] if groups else "all" for k in plans[tag]}
        if len(labels) != 1:
            continue
        # Same bounded KL + mismatch objective as the search, but only for
        # composing an extra proposal. It cannot override the adoption gate.
        label, = labels
        m = scores[tag]
        kl = m["kl_divergence"]
        penalty = kl/(1+kl) + 1 - m["top1_matches"]/m["positions"]
        winners[label] = min(winners.get(label, (math.inf, "")), (penalty, tag))
    if len(winners) > 1:
        combined = {key: fmt for _, tag in winners.values() for key, fmt in plans[tag].items()}
        validate(combined, current, groups, sizes)
        if combined not in choices.values():
            choices["best-groups"] = combined
    return choices, {label: value[1] for label, value in winners.items()}


def compare(job, reader, documents, plans, load, identity, stage, score):
    """Durably commit finished candidates. No training or REPORT rows enter this function."""
    positions = sum(len(r["ids"])-1 for r in documents)
    doc_hash = _digest(documents)
    key = _digest([VERSION, identity, stage, doc_hash, plans])
    book = job.state.setdefault("kl_trials", {})
    cached = book.get(stage, {})
    if cached.get("key") != key:
        cached = {}
    seals = cached.get("score_sha256", {})
    scores = {tag: m for tag, m in cached.get("scores", {}).items()
              if tag in plans and _valid(m, positions)
              and seals.get(tag) == _digest([key, tag, m])}
    counts = Counter()
    for r in documents:
        counts[r["label"]] += len(r["ids"])-1
    book[stage] = dict(key=key, documents=len(documents), positions=positions,
                       token_ids_sha256=doc_hash, by_domain=dict(counts), scores=scores,
                       score_sha256={tag: seals[tag] for tag in scores})
    pending = {tag: changes for tag, changes in plans.items() if tag not in scores}
    print(f"RCO · KL {stage} · {positions:,} positions · {len(plans)} plans · "
          f"{len(scores)} verified from checkpoint", flush=True)

    def commit(tag, metrics):
        if tag not in pending or tag in scores or not _valid(metrics, positions):
            raise ValueError(f"Invalid paired KL probe result for {tag}")
        scores[tag] = dict(metrics)
        book[stage]["score_sha256"][tag] = _digest([key, tag, metrics])
        job.save(f"KL {stage} {len(scores)}/{len(plans)}", kl_trials=book)
        print(f"RCO · KL {stage} {len(scores)}/{len(plans)} · {tag} · "
              f"KL {metrics['kl_divergence']:.7f} · Top-1 "
              f"{metrics['top1_agreement_pct']:.4f}% ({metrics['top1_matches']}/{positions})", flush=True)

    if pending:
        score(reader, job, documents, pending, load, commit)
    if scores.keys() != plans.keys():
        raise ValueError("Incomplete paired KL comparison")
    return book[stage]


def _sha(buf):
    return hashlib.sha256(memoryview(buf).cast("B")).hexdigest()


def _source_hash(store):
    """Bind reusable scores to the actual BF16 payload, even if an mtime was preserved."""
    files = sorted({entry.file for entry in store.entries.values()})
    if not files:
        raise ValueError("Missing BF16 reference shards")
    sums = []
    for i, path in enumerate(files, 1):
        print(f"RCO · KL · verifying BF16 reference {i}/{len(files)} · {path.name}", flush=True)
        with path.open("rb") as f:
            sums.append((path.name, hashlib.file_digest(f, "sha256").hexdigest()))
    return _digest([store.signature, sums])


def _prior_tensors(job, reader):
    """Optional recovery from a completed, superseded scratch GGUF owned by this job."""
    import dense31 as d

    for slot in ("a", "b", "c"):
        if slot == job.state["slot"]:
            continue
        path = job.path(slot + ".part")
        if not path.is_file() or path.stat().st_size < 32:
            continue
        # A cancelled encoder may have left an incomplete scratch file.
        try:
            gg = d.gguf.GGUFReader(path, mode="r")
            if len(gg.tensors) == len(reader.tensors):
                yield {t.name: t for t in gg.tensors}
        except (OSError, ValueError, IndexError, KeyError, TypeError, OverflowError):
            continue


def _temporary_weight(job, data, size):
    """Do not leave views into a .part slot that the next GGUF writer can truncate."""
    from . import disk_guard

    disk_guard.check(job.folder)
    if shutil.disk_usage(job.folder).free < size + 2**30:
        raise OSError("Insufficient space for RCO option recovery")
    with tempfile.TemporaryFile(dir=job.folder) as f:
        if f.write(memoryview(data).cast("B")) != size:
            raise OSError("Incomplete RCO option recovery")
        f.flush()
        return np.memmap(f, dtype=np.uint8, mode="r", shape=(size,))


def _packed(job, reader, cache, needed, *, spec=None):
    """Verify only referenced choices. Map the option bank once, never extend live views."""
    from .quant_block import Packed
    if spec is None:
        from .quant_adjacent import spec

    path = job.path("options.bin")
    bank = (np.memmap(path, dtype=np.uint8, mode="r")
            if path.is_file() and path.stat().st_size else None)
    values, hashes = {}, {}
    recovered = regenerated = 0
    previous = None
    for key, fmt in sorted(needed):
        name = key + "|" + fmt
        kind, shape, width, block, size = spec(key, fmt)
        if name not in cache.entries:
            raise ValueError(f"Missing trained RCO option hash for {name}")
        start, length, expected = cache.entries[name]
        if start < 0 or length != size:
            raise ValueError(f"Invalid RCO option extent: {name}")
        buf = None
        if bank is not None and start + length <= bank.size:
            buf = bank[start:start+length]
            if _sha(buf) != expected:
                raise ValueError(f"RCO option checksum mismatch: {name}")
        if buf is None:
            if previous is None:
                previous = list(_prior_tensors(job, reader))
            for tensors in previous:
                t = tensors.get(reader.names[key])
                if (t is not None and t.tensor_type == kind and t.n_bytes == size
                        and _sha(t.data) == expected):
                    buf = _temporary_weight(job, t.data, size)
                    recovered += 1
                    break
        if buf is None:
            # A legacy completed 06 normally has already released options.bin.
            # Re-encode only a needed matrix, never repeat the 32 training steps.
            alt = cache.encode(key, fmt)
            if (alt.kind.name != fmt or tuple(alt.shape) != shape or alt.data.nbytes != size
                    or _sha(alt.data) != expected):
                raise ValueError(f"Recreated RCO weight differs from trained option: {name}")
            buf = _temporary_weight(job, alt.data, size)
            del alt
            regenerated += 1
        values[key, fmt] = Packed(buf.reshape(shape[0], shape[1]//width, block), kind, shape, width)
        hashes[name] = expected
    print(f"RCO · KL probe · {len(values)} verified options · {recovered} from GGUF · "
          f"{regenerated} regenerated", flush=True)
    return values, hashes


def verify_export(parent_handle, handle, overrides):
    """Audit the GGUF itself, including the tied head and non-projection tensors."""
    import dense31 as d

    handle.flush()
    before = d.gguf.GGUFReader(parent_handle, mode="r")
    after = d.gguf.GGUFReader(handle, mode="r")
    old = {t.name: t for t in before.tensors}
    new = {t.name: t for t in after.tensors}
    if (len(old) != len(before.tensors) or len(new) != len(after.tensors)
            or old.keys() != new.keys() or not overrides.keys() <= new.keys()):
        raise ValueError("RCO export tensor set changed")
    changed = {}
    delta = 0
    for name, t in new.items():
        prev = old[name]
        if tuple(t.shape) != tuple(prev.shape):
            raise ValueError(f"RCO export changed tensor shape: {name}")
        if name in overrides:
            option = overrides[name]
            digest = _sha(t.data)
            if (t.tensor_type != option.kind or t.n_bytes != option.data.nbytes
                    or digest != _sha(option.data)):
                raise ValueError(f"RCO export differs from scored weight: {name}")
            diff = int(t.n_bytes) - int(prev.n_bytes)
            delta += diff
            changed[name] = dict(before=prev.tensor_type.name, after=t.tensor_type.name,
                                 bytes_delta=diff, sha256=digest, parent_sha256=_sha(prev.data))
        elif (t.tensor_type != prev.tensor_type or t.n_bytes != prev.n_bytes
              or _sha(t.data) != _sha(prev.data)):
            raise ValueError(f"Unselected RCO tensor changed: {name}")
    if delta:
        raise ValueError("RCO export changed total GGUF payload bytes")
    return dict(changed=changed, unchanged=len(new)-len(changed), bytes_delta=delta)


def select(reader, job, plans, dps, states, current, groups, cache, *, score=None):
    from .quant_adjacent import spec
    if score is None:
        from .quant_kl_probe import score_plans as score

    sets, hashes = job.benchmark
    rows = sets["SELECTION"]
    selection_hash = _digest(rows)
    if (selection_hash != hashes["SELECTION"]
            or job.state["benchmark_hashes"]["SELECTION"] != selection_hash):
        raise ValueError("RCO selection documents changed")
    screen, confirm = panels(rows)
    sizes = {}
    for plan in plans:
        for key, fmt in plan.items():
            t = reader.tensors[reader.names[key]]
            if t.tensor_type.name != current[key]:
                raise ValueError(f"RCO parent format changed: {key}")
            sizes[key, current[key]] = int(t.n_bytes)
            sizes[key, fmt] = spec(key, fmt)[-1]
    candidates = propose(plans, dps, states, current, groups, sizes)
    needed = {item for changes in candidates.values() for item in changes.items()}
    packed, weights = _packed(job, reader, cache, needed)
    identity = dict(parent_sha256=job.state["digest"], reference_sha256=_source_hash(reader.store),
                    selection_sha256=selection_hash, weights=weights, groups=groups,
                    assignment_sha256=_digest(current))

    def load(key, fmt):
        return packed[key, fmt]

    first = compare(job, reader, screen, candidates, load, identity, "screen", score)
    final, winners = shortlist(candidates, first["scores"], current, groups, sizes)
    second = compare(job, reader, confirm, final, load, identity, "confirm", score)
    scores = second["scores"]
    passing = [tag for tag in final if better(scores[tag], scores["parent"])]
    tag = min(passing, key=lambda t: _rank(t, scores, final)) if passing else "parent"
    chosen = final[tag]
    validate(chosen, current, groups, sizes)
    comparison = dict(version=VERSION, parent_sha256=identity["parent_sha256"],
                      reference_sha256=identity["reference_sha256"], selection_sha256=selection_hash,
                      option_sha256=weights, plans=candidates, screen=first, group_winners=winners,
                      finalists=final, confirm=second, winner=tag)
    finalists = [dict(tag=t, kl=m["kl_divergence"], top1_matches=m["top1_matches"],
                      changed=len(final[t])) for t, m in scores.items()]
    print(f"RCO · KL confirmed {tag} · {len(chosen)} changed · "
          f"KL {scores[tag]['kl_divergence']:.7f} · Top-1 {scores[tag]['top1_agreement_pct']:.4f}%",
          flush=True)
    return chosen, {k: load(k, f) for k, f in chosen.items()}, comparison, finalists
