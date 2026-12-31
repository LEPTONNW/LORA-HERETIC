# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score read-only adjacent GGML plans on selection documents, without writing GGUFs."""
from __future__ import annotations

import copy
import hashlib
import json
from collections import defaultdict

import numpy as np
import torch

from . import disk_guard, quant_bench as bench
from .quant_report import _metrics
from .quant_sampling import GIB, device_room

GROUP_SIZE = 8


class _Reader:
    """Keep the caller's CPU reader, GGUF payload and weight-error counters untouched."""
    def __init__(self, reader, device):
        self.base = copy.copy(reader)
        self.base.device = device
        self.store = reader.store

    def pair(self, key, layer, *, rows=None, measure=False, student_only=False):
        return self.base.pair(key, layer, rows=rows, measure=False, student_only=student_only)


def _alternate(load, key, fmt, device):
    from .quant_adjacent import spec

    alt = load(key, fmt)
    kind, shape, width, _, size = spec(key, fmt)
    # Validate the native dequantizer's input length before touching its pointer.
    if (alt.kind != kind or tuple(alt.shape) != shape or alt.width != width
            or alt.data.dtype != np.uint8 or not alt.data.flags.c_contiguous
            or alt.data.nbytes != size):
        raise ValueError(f"Invalid KL screening option: {key} / {fmt}")
    return alt.decode().to(torch.bfloat16).to(device)


def _fork(states, slots, plans, paths):
    """Split intact prefixes only where the next block differs. Never merge divergent states."""
    branches = {}
    for tag, slot in slots.items():
        changes = tuple((local, key, plans[tag][key])
                        for local, key in paths.items() if key in plans[tag])
        branches.setdefault((slot, changes), []).append(tag)
    tasks = defaultdict(list)
    claimed = set()
    fresh = max(slots.values()) + 1
    for (old, changes), tags in branches.items():
        if old in claimed:
            slot = fresh
            fresh += 1
            states[slot].copy_(states[old])
        else:
            slot = old
            claimed.add(old)
        for tag in tags:
            slots[tag] = slot
        tasks[changes].append(slot)
    return tasks


def _apply(config, index, params, states, slots, layout, angles, pos, safe):
    from capture_dense31 import Gemma4TextDecoderLayer

    with torch.device("meta"):
        block = Gemma4TextDecoderLayer(config, index)
    block.load_state_dict(params, strict=True, assign=True)
    block.eval()
    kind = config.layer_types[index]
    window = config.sliding_window if kind == "sliding_attention" else None
    for slot in slots:
        for spans, chunk in bench._windows(layout, window, safe):
            # Each slot uses the same prompt grouping, mask and chunk-local KV
            # as the saved-file benchmark, never another candidate's KV.
            for _ in bench._forward((block,), states[slot:slot+1], spans, angles[kind],
                                    pos, window, chunk, measure=False):
                pass


def _advance(reader, states, slots, plans, paths, index, first, teacher, load,
             config, layout, angles, pos, safe):
    # Function scope releases the old block before reading the next one.
    source, base = {}, {}
    for local, key in paths.items():
        source[local], base[local] = reader.pair(key, index, student_only=not teacher)
    args = layout, angles, pos, safe
    if teacher:
        _apply(config, index, source, states, [0], *args)
    del source
    if index < first:
        _apply(config, index, base, states, [1], *args)
        return
    for changes, targets in _fork(states, slots, plans, paths).items():
        params = base.copy()
        for local, key, fmt in changes:
            params[local] = _alternate(load, key, fmt, pos.device)
        _apply(config, index, params, states, targets, *args)
        del params


def _normalize(reader, states, slots, teacher, config, d, device):
    from capture_dense31 import Gemma4RMSNorm

    ref, base = reader.pair(d.pre+"norm.weight", 60, student_only=not teacher)
    norm = Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device, d.bf)
    for slot in ([0] if teacher else []) + slots:
        norm.weight.copy_(ref if slot == 0 else base)
        for tile in states[slot].split(2048):
            tile.copy_(norm(tile.to(device)))


def _config(d):
    from capture_dense31 import Gemma4TextConfig

    cfg = Gemma4TextConfig(**json.loads((d.cfg/"config.json").read_bytes())["text_config"])
    if (cfg.num_kv_shared_layers or cfg.hidden_size_per_layer_input
            or cfg.max_position_embeddings < bench.data.LIMIT or len(cfg.layer_types) != 60):
        raise ValueError("Unsupported Gemma 4 31B KL screening configuration")
    cfg._attn_implementation = "sdpa"
    return cfg


def _score(reader, job, layout, plans, load, commit, device, safe):
    import dense31 as d
    from capture_dense31 import Gemma4TextRotaryEmbedding

    config = _config(d)
    paths = [d.paths(i) for i in range(len(config.layer_types))]
    layers = {key: i for i, mapping in enumerate(paths) for key in mapping.values()}
    changed = {key for plan in plans.values() for key in plan}
    if not changed.issubset(layers):
        raise ValueError("KL screening can only change decoder matrices")
    first = min((layers[key] for key in changed), default=len(paths))
    w = _Reader(reader, device)
    w.base.safe = safe
    head = d.pre+"embed_tokens.weight"
    width = config.hidden_size
    pos = torch.arange(bench.data.LIMIT, device=device).unsqueeze(0)
    rope = Gemma4TextRotaryEmbedding(config, device=device)
    stub = torch.empty((1, 1, width), device=device, dtype=d.bf)
    angles = {t: rope(stub, pos, t) for t in set(config.layer_types)}
    tags = list(plans)
    batch = min(len(tags), GROUP_SIZE if not safe else 4)
    n = len(layout.ids)
    # Slot 0 is the final reference and slot 1 the immutable parent prefix.
    # Slots 2.. are recycled between groups. No full vocabulary cache on disk.
    with bench._storage(job, n, width, device, d.bf, safe, lanes=2+batch) as states:
        bench._embed(w, states, layout.ids, head, device)
        for start in range(0, len(tags), batch):
            teacher = start == 0
            slots = dict.fromkeys(tags[start:start+batch], 2)
            label = f"RCO · KL probe · {start+1}–{start+len(slots)}/{len(tags)} · {n:,} positions"
            print(label, flush=True)
            for i in range(0 if teacher else first, len(paths)):
                disk_guard.check()
                if i == first:
                    states[2].copy_(states[1])
                _advance(w, states, slots, plans, paths[i], i, first, teacher, load,
                         config, layout, angles, pos, safe)
                if not (i+1) % 10:
                    print(f"{label} · layer {i+1}/{len(paths)}", flush=True)
            if first == len(paths):
                states[2].copy_(states[1])
            live = sorted(set(slots.values()))
            _normalize(w, states, live, teacher, config, d, device)
            values = bench._heads(w, [states[0], *(states[s] for s in live)], head,
                                  config.final_logit_softcapping, device,
                                  vt=4096 if safe else 8192, pt=512 if safe else 2048,
                                  progress=lambda *_: disk_guard.check())
            scores = {s: _metrics(v, ~layout.report) for s, v in zip(live, values, strict=True)}
            for tag, slot in slots.items():
                commit(tag, dict(scores[slot]))
        del states


@torch.inference_mode()
def score_plans(reader, job, documents, candidates, load, commit):
    """Evaluate pending selection-only plans. A resumed subset need not include the parent."""
    if not candidates:
        return {}
    if not documents or any(not 2 <= len(row["ids"]) <= bench.data.LIMIT for row in documents):
        raise ValueError("Invalid KL screening documents")
    layout = bench.Layout(dict(SELECTION=documents, REPORT=[]))
    done = {}
    # Changing prompt padding, KV tile length or the softmax partition after a
    # restart could change the last bits of an otherwise identical score.
    panel = hashlib.sha256(bench.data._canonical(documents)).hexdigest()
    state = getattr(job, "state", {})
    geometry = state.setdefault("kl_probe_geometry", {})
    locked = geometry.get(panel)
    if locked is not None and type(locked) is not bool:
        raise ValueError("Invalid saved KL screening geometry")
    if locked is None and any(isinstance(row, dict) and row.get("token_ids_sha256") == panel
                              and row.get("scores") for row in state.get("kl_trials", {}).values()):
        raise ValueError("Cannot compare KL scores from an unknown screening geometry")

    def save(tag, metrics):
        geometry[panel] = safe
        commit(tag, metrics)
        done[tag] = metrics

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    safe = locked if locked is not None else device.type == "cuda" and device_room(device) < 7*GIB
    pending = dict(candidates)
    try:
        _score(reader, job, layout, pending, load, save, device, safe)
        return done
    except torch.cuda.OutOfMemoryError:
        if panel in geometry:
            print("RCO · KL probe · VRAM 부족 · 저장한 평가와 같은 배치 크기로만 재개 가능", flush=True)
            raise
        if safe or device.type != "cuda":
            raise
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    safe = True
    print("RCO · KL probe · VRAM 부족 · 동일 문서로 작은 배치 재시도", flush=True)
    _score(reader, job, layout, pending, load, save, device, safe)
    return done
