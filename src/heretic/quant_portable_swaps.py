# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stage 06. Test byte-neutral swaps against the current full selection score."""
from __future__ import annotations

import json
import math
import os
import struct

from . import disk_guard, quant_portable_encode as codec, quant_portable_gguf as layout
from .quant_block_guard import selection_passes
from .quant_resume import _path


def _risk(item):
    loss, validation = (float(item[k]) for k in ("loss", "validation"))
    if not all(math.isfinite(x) and x >= 0 for x in (loss, validation)):
        raise ValueError("Invalid RCO swap measurements")
    return .5 * (loss + validation)


def _pair(run, rows, importance, group):
    """Find the best positive gradient-weighted gain without a quadratic pair table."""
    active = {key for layer in run.by_layer.values() for key in layer}
    profile = run.job.state["identity"]["profile"]
    aliases = getattr(run.model, "original_names", {})
    donors, winner = {}, None
    ordered = sorted((abs(float(importance[key])), key)
                     for key in active.intersection(importance, rows) - run.protected)
    for gradient, key in ordered:
        if not math.isfinite(gradient):
            raise ValueError("Non-finite output KL sensitivity")
        info, row, current = run.inventory[key], rows[key], run.plan[key]
        actual = aliases.get(key, key)
        if layout.group(actual) != group or row["group"] != group:
            continue
        if tuple(row["shape"]) != tuple(info.shape):
            raise ValueError(f"Stale sensitivity layout for {key}")
        items = row["types"]
        if current not in items:
            continue
        size = layout.size(run.gguf, info, current)
        risk = _risk(items[current])
        if items[current]["bytes"] != size:
            raise ValueError(f"Stale sensitivity size for {key}")
        for kind in layout.choices(actual, info, profile):
            if kind == current or kind not in items:
                continue
            new_size = layout.size(run.gguf, info, kind)
            if items[kind]["bytes"] != new_size:
                raise ValueError(f"Wrong {kind} byte count for {key}")
            gain = gradient * (risk - _risk(items[kind]))
            if new_size < size:
                # Every donor considered later by this ordered sweep has
                # sensitivity no greater than the prospective recipient.
                bucket = (tuple(info.shape), kind, current)
                candidate = (gain, -gradient, key)
                if bucket not in donors or candidate > donors[bucket]:
                    donors[bucket] = candidate
            elif new_size > size and gain > 0:
                donor = donors.get((tuple(info.shape), current, kind))
                if donor is None or gradient <= -donor[1] or gain + donor[0] <= 0:
                    continue
                pair = (gain + donor[0], key, donor[2])
                if winner is None or pair > winner:
                    winner = pair
    if winner is None:
        return None
    _, receiver, donor = winner
    return receiver, donor


def _header(reader, run, proposal):
    """Retain the exact GGUF metadata. Rewrite descriptor types and aligned offsets."""
    header = bytearray(reader.data[:reader.data_offset])
    endian = "<" if reader.byte_order == "I" else ">"
    cursor, expected = 0, {}
    alignment = reader.alignment
    for tensor in reader.tensors:
        key = tensor.name
        source = run.inventory[key]
        shape = list(map(int, source.shape))
        if (list(map(int, tensor.shape[::-1])) != shape or tensor.tensor_type.name != run.plan[key]
                or tensor.n_bytes != layout.size(run.gguf, source, run.plan[key])):
            raise ValueError(f"Incumbent no longer matches plan for {key}")
        kind = proposal[key]
        size = layout.size(run.gguf, source, kind)
        field = tensor.field
        start = field.offset + sum(int(p.nbytes) for p in field.parts[:-2])
        old, offset = struct.unpack_from(endian + "IQ", header, start)
        if old != int(tensor.tensor_type) or offset + reader.data_offset != tensor.data_offset:
            raise ValueError(f"Invalid GGUF descriptor for {key}")
        struct.pack_into(endian + "IQ", header, start,
                         int(run.gguf.GGMLQuantizationType[kind]), cursor)
        cursor += size
        cursor += -cursor % alignment
        expected[key] = dict(shape=shape, type=kind, bytes=size)
    if set(expected) != set(proposal) or len(header)+cursor != len(reader.data):
        raise ValueError("Stage 06 swap changed the aligned file budget")
    return header, expected


def _candidate(run, proposal):
    from .quant_portable import _write

    parent, out = run.incumbent(), run.candidate()
    if (parent == out or parent.resolve() != parent or out.resolve() != out
            or parent.stat().st_nlink != 1 or out.exists() and out.stat().st_nlink != 1):
        raise ValueError("Unsafe stage 06 candidate slot")
    changes = [key for key in proposal if run.plan[key] != proposal[key]]
    if len(changes) != 2 or any(k in run.protected for k in changes):
        raise ValueError("Expected two unprotected swap operands")
    a, b = changes
    aliases = getattr(run.model, "original_names", {})
    if (tuple(run.inventory[a].shape) != tuple(run.inventory[b].shape)
            or layout.group(aliases.get(a, a)) != layout.group(aliases.get(b, b))
            or (run.plan[a],run.plan[b]) != (proposal[b],proposal[a])):
        raise ValueError("Stage 06 must preserve each group's byte budget")
    reader = run.gguf.GGUFReader(str(parent))
    header, expected = _header(reader, run, proposal)
    disk_guard.check(out)
    with out.open("wb") as fp, parent.open("rb") as src:
        fp.write(header)
        for tensor in reader.tensors:
            key = tensor.name
            start = fp.tell()
            disk_guard.check(out)
            if key not in changes:
                src.seek(tensor.data_offset)
                remaining = int(tensor.n_bytes)
                while remaining:
                    data = src.read(min(remaining, 8 << 20))
                    if not data:
                        raise EOFError(f"Incomplete GGUF parent at {key}")
                    fp.write(data)
                    remaining -= len(data)
            else:
                info = run.inventory[key]
                inputs, label = codec.moments(run.names.get(key, ()), run.paths, info.shape[-1],
                                              codec.seed_for(key))
                if label == "activations":
                    inputs,_ = codec.aligned(run.model,key,inputs,codec.seed_for(key))
                _write(fp, key, info, run.gguf.GGMLQuantizationType[proposal[key]],
                       inputs, "high", run.work)
            if fp.tell() - start != expected[key]["bytes"]:
                raise ValueError(f"Incomplete stage 06 output at {key}")
            fp.write(bytes(-fp.tell() % reader.alignment))
        fp.flush()
        os.fsync(fp.fileno())
    if out.stat().st_size != parent.stat().st_size:
        raise ValueError("Stage 06 swap changed the file size")
    layout.verify(out, expected)
    return out


def reassign(run, importance):
    """Score one conservative change per group, always against the last winner."""
    path = _path(run.work, "measured-high.json")
    if not path.is_file():
        print("RCO · no high-quality measurements for KL swaps", flush=True)
        return
    rows = json.loads(path.read_bytes())["rows"]
    for group in ("attention", "mlp"):
        tag = "kl-swap-" + group
        if tag in run.state["done"]:
            continue
        pair = _pair(run, rows, importance, group)
        if not pair:
            print(f"RCO · {group} · no positive byte-neutral pair", flush=True)
            continue
        a, b = pair
        proposal = dict(run.plan)
        proposal[a], proposal[b] = proposal[b], proposal[a]
        print(f"RCO · {group} · {a} → {proposal[a]} · {b} → {proposal[b]}", flush=True)
        path = _candidate(run, proposal)
        report = run.score(path, tag, plan=proposal)
        accepted = selection_passes(run.state["quality"]["selection"], report["selection"])
        run.commit(tag, report, accepted, plan=proposal,
                   swapped={a:proposal[a], b:proposal[b]}, byte_delta=0)
