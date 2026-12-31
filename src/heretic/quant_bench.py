# SPDX-License-Identifier: AGPL-3.0-or-later
"""Full-prompt KL on two independent 128k suites, streamed one Gemma block at a time."""
from __future__ import annotations

import json
import math
import shutil
import tempfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np
import torch

from . import disk_guard
from . import quant_bench_data as data
from .memory_tiers import try_buffer
from .quant_sampling import GIB, device_room, host_room


def bind(job, folder):
    """Pin both suites before the first comparison. Jobs predating this protocol stay untouched."""
    if "benchmark_recipe" not in job.state:
        return
    if job.state["benchmark_recipe"] != data.VERSION:
        raise ValueError("Unknown prompt benchmark version")
    sets, hashes = data.prepare(folder, job.state["identity"]["tokenizer"])
    if job.state.get("benchmark_hashes", hashes) != hashes:
        raise ValueError("Benchmark inputs changed since the checkpoint")
    if "benchmark_hashes" not in job.state:
        job.save(benchmark_hashes=hashes)
    job.benchmark = (sets, hashes)
    _validate_resume(job)


def _check_split(job, split, fingerprint, metrics, groups=None):
    """A KL loss or a different suite must never be used as a benchmark score."""
    from .quant_selection import _valid

    sets, hashes = job.benchmark
    rows = sets[split]
    positions = data.BUDGET - len(rows)
    if (not fingerprint or fingerprint != hashes[split]
            or hashes["SELECTION"] == hashes["REPORT"]
            or metrics.get("positions") != positions or not _valid(metrics)
            or not 0 <= metrics["kl_p95"] <= metrics["kl_max"] < math.inf):
        raise ValueError(f"Invalid {split} benchmark identity, positions or metrics")
    if groups is None:
        return
    # These groups partition the prompt positions. First-token, tool body and
    # late-context statistics are overlapping slices and must not be added.
    counts = Counter(row["label"] for row in rows)
    if (groups.keys() != data.QUOTAS.keys()
            or any(m["positions"] != data.QUOTAS[key] - counts[key] or not _valid(m)
                   for key, m in groups.items())
            or sum(m["top1_matches"] for m in groups.values()) != metrics["top1_matches"]
            or not math.isclose(math.fsum(m["kl_divergence"] * m["positions"] for m in groups.values())
                                / positions, metrics["kl_divergence"], rel_tol=1e-9, abs_tol=1e-12)):
        raise ValueError(f"Inconsistent {split} benchmark group totals")


def _check_result(job, quality):
    if (quality["benchmark"]["version"] != data.VERSION or quality["source_dtype"] != "BF16"
            or quality["benchmark"]["tokens_per_split"] != data.BUDGET):
        raise ValueError("Unexpected full-prompt benchmark protocol")
    for split, item in (("SELECTION", quality["selection"]), ("REPORT", quality)):
        if (item["input_set"] != f"{data.VERSION}.{split}" or item["input_tokens"] != data.BUDGET
                or item["sequences"] != len(job.benchmark[0][split]) or item["sequence_length"] != data.LIMIT):
            raise ValueError(f"Unexpected {split} input layout")
        _check_split(job, split, item["token_ids_sha256"], item["metrics"], item["by_group"])


def _check_rank(rank, metrics, nmse, *, policy=None):
    """Replay must rank by the selection benchmark, never a train loss or report score."""
    from .quant_guard import score_vector

    expected = score_vector((metrics["kl_divergence"], metrics["kl_p95"],
                             1 - metrics["top1_matches"]/metrics["positions"], nmse),policy=policy)
    if len(rank) != len(expected) or any(not math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-12)
                                         for x, y in zip(rank, expected)):
        raise ValueError("Saved rank differs from selection benchmark")


def _validate_resume(job):
    # Check candidates restored without a new forward pass, before ranking.
    state = job.state
    phase = state.get("stage_best") or {}
    for quality in (phase.get("result", {}).get("quality"), state.get("baseline"), state.get("refine_initial"), state.get("refine_best"),
                    state.get("winner", {}).get("quality"), state.get("refine_last", {}).get("quality")):
        if quality is not None:
            _check_result(job, quality)
    if phase:
        from .quant_guard import rank
        if list(rank(phase["result"]["quality"], policy=state["acceptance_policy"])) != phase["rank"]:
            raise ValueError("GGUF phase leader rank differs from checkpoint")
    for row in state.get("records", []):
        _check_split(job, "SELECTION", row["token_ids_sha256"], row["metrics"], row["by_group"])
        _check_split(job, "REPORT", row["report_token_ids_sha256"], row["report_metrics"], row["report_by_group"])
        if len(row.get("rank", ())) == 5:
            _check_rank(row["rank"], row["metrics"], row["mean_hidden_nmse"],
                        policy=state.get("acceptance_policy"))
    for row in state.get("refine_history", []):
        _check_split(job, "SELECTION", row["selection_hash"], row["selection_metrics"])
        _check_split(job, "REPORT", row["report_hash"], row["report_metrics"])
        _check_rank(row["selection"], row["selection_metrics"], row["selection"][-1])


class Layout:
    """No inter-prompt attention. One predictable token per row, no padding in the metrics."""
    def __init__(self, sets):
        prompts = sorted(((s, r) for s in data.SPLITS for r in sets[s]),
                         key=lambda x: len(x[1]["ids"]))
        n = sum(len(r["ids"])-1 for _, r in prompts)
        self.ids = torch.empty(n, dtype=torch.long)
        self.report = torch.zeros(n, dtype=torch.bool)
        self.first = torch.zeros_like(self.report)
        self.tags = torch.empty(n, dtype=torch.int32)
        self.calls = torch.zeros_like(self.report)
        self.late = torch.zeros_like(self.report)
        self.spans = []
        start = 0
        for split, row in prompts:
            # Logit i predicts token i+1. The initial BOS has no preceding logit.
            size = len(row["ids"])-1
            sl = slice(start, start+size)
            self.ids[sl] = torch.tensor(row["ids"][:-1], dtype=torch.long)
            self.first[start] = True
            self.report[sl] = split == "REPORT"
            self.tags[sl] = list(data.QUOTAS).index(row["label"])
            if "call" in row:
                a, b = row["call"]
                # Include the function name and arguments, exclude the delimiters.
                self.calls[start+a:start+b-1] = True
            if row["label"] == "long" and size >= 8192:
                self.late[start+8191:start+size] = True
            self.spans.append((start, size))
            start += size

    def batches(self, capacity):
        batch = []
        for offset, size in self.spans:
            if batch and (len(batch)+1)*size > capacity:
                yield batch
                batch = []
            batch.append((offset, size))
        if batch:
            yield batch


class _LayerKV:
    """One sequence batch and one layer only. Store at most the required past KV."""
    def __init__(self, window):
        self.window = window
        self.kv = None

    def update(self, key, value, layer_idx, *args, **kwargs):
        if self.kv is not None:
            key = torch.cat((self.kv[0], key), dim=2)
            value = torch.cat((self.kv[1], value), dim=2)
        start = max(0, key.shape[2] - self.window + 1) if self.window else 0
        self.kv = (key[:, :, start:], value[:, :, start:])
        return key, value


def _mask(pos, offset, end, window, dtype):
    # Explicit absolute coordinates are needed for non-square SDPA with past keys.
    start = max(0, offset-window+1) if window else 0
    q = pos[0, offset:end, None]
    k = pos[0, None, start:end]
    invalid = k > q
    if window:
        invalid |= k <= q-window
    mask = torch.zeros(invalid.shape, device=pos.device, dtype=dtype)
    return mask.masked_fill_(invalid, torch.finfo(dtype).min)[None, None]


def _forward(blocks, states, spans, angles, pos, window, chunk, *, measure=True):
    """Right-pad only within a batch. Read each slice before overwriting it in place."""
    device = pos.device
    width = states.shape[-1]
    length = spans[-1][1]
    offset0 = spans[0][0]
    kv = [_LayerKV(window) for _ in blocks]
    for offset in range(0, length, chunk):
        end = min(length, offset+chunk)
        sliced = tuple(x[:, offset:end] for x in angles)
        mask = _mask(pos, offset, end, window, states.dtype)
        # Multiple prompts per batch only when they fit in a single chunk.
        if len(spans) == 1:
            left, right = offset0+offset, offset0+end
            flat = states[:, left:right]
            inputs = flat.unsqueeze(1).to(device)
        else:
            assert offset == 0 and end == length
            sizes = [n for _, n in spans]
            flat = states[:, offset0:offset0+sum(sizes)]
            indices = torch.arange(end, device=device)[None, :] < torch.tensor(sizes, device=device)[:, None]
            inputs = torch.zeros((len(blocks), len(spans), length, width), device=device, dtype=states.dtype)
            inputs[:, indices] = flat.to(device)
        outputs = []
        for j, block in enumerate(blocks):
            out = block(inputs[j], shared_kv_states={}, position_embeddings=sliced,
                        attention_mask=mask, position_ids=pos[:, offset:end],
                        cache=kv[j] if length > chunk else None)
            outputs.append(out[0] if len(spans) == 1 else out[indices])
        y = torch.stack(outputs)
        if measure:
            ref, enc = y.float()
            nmse = (enc-ref).square().sum(1) / ref.square().sum(1).clamp_min(1e-20)
        flat.copy_(y)
        if measure:
            yield (offset0+offset), nmse


@contextmanager
def _storage(job, n, width, device, dtype, safe, *, lanes=2):
    need = lanes*n*width*torch.empty((), dtype=dtype).element_size()
    shape = (lanes, n, width)
    percent = 85 if safe else 90
    reserve = (12 if safe else 6)*GIB
    if device.type == "cuda" and device_room(device, percent) >= need + reserve:
        states = try_buffer(lambda: torch.empty(shape, dtype=dtype, device=device))
        if states is not None:
            print(f"Bench · VRAM · {need/GIB:.2f} GiB", flush=True)
            yield states
            return
    from .bf16_cache import prioritize
    if prioritize(need + GIB, lambda: host_room(percent)) >= need + GIB:
        states = try_buffer(lambda: torch.empty(shape, dtype=dtype))
        if states is not None:
            print(f"Bench · RAM · {need/GIB:.2f} GiB", flush=True)
            yield states
            return
    disk_guard.check(job.folder)
    if shutil.disk_usage(job.folder).free < need + 2*GIB:
        raise OSError(f"프롬프트 평가 임시 공간 부족 · {need/GIB+2:.1f} GiB 필요")
    print(f"Bench · SSD · {need/GIB:.2f} GiB", flush=True)
    # The temporary file belongs to this evaluation only.
    with tempfile.TemporaryFile(dir=job.folder) as file:
        file.truncate(need)
        mapped = np.memmap(file, dtype=np.uint16, mode="r+", shape=shape)
        yield torch.from_numpy(mapped).view(dtype)


def _embed(w, states, ids, head, device):
    # Read only vocabulary rows in use, in page-sized runs rather than 256k random reads.
    width = states.shape[-1]
    scale = torch.tensor(math.sqrt(width), dtype=states.dtype, device=device)
    vocab = w.store.entries[head].shape[0]
    for page in (ids // 4096).unique().tolist():
        start = page * 4096
        idx = ((ids >= start) & (ids < start+4096)).nonzero().flatten()
        rows = (ids[idx]-start).to(device)
        pair = w.pair(head, 60, rows=(start, min(4096, vocab-start)), measure=False)
        dst = idx.to(states.device)
        for j in range(2):
            states[j].index_copy_(0, dst, (pair[j][rows]*scale).to(states.device))


def _blocks(w, d, config, i, device, decoder):
    tensors = [{}, {}]
    w.begin()
    for local, key in d.paths(i).items():
        tensors[0][local], tensors[1][local] = w.pair(key, i)
    w.end(i)
    blocks = []
    for params in tensors:
        with torch.device("meta"):
            block = decoder(config, i)
        block.load_state_dict(params, strict=True, assign=True)
        blocks.append(block.eval())
    return blocks


def _head(w, states, head, cap, device, *, vt=8192, pt=2048, progress=None):
    """Merge softmax partitions over vocabulary and tile positions independently."""
    vocab = w.store.entries[head].shape[0]
    n = states.shape[1]
    sums = torch.full((2, n), -torch.inf, dtype=torch.float64, device=device)
    peaks = torch.full((2, n), -torch.inf, dtype=torch.float32, device=device)
    wins = torch.zeros((2, n), dtype=torch.long, device=device)
    best = torch.full((n, 2), -torch.inf, dtype=torch.float32, device=device)
    mean = torch.zeros(n, dtype=torch.float64, device=device)
    for start in range(0, vocab, vt):
        size = min(vt, vocab-start)
        matrices = w.pair(head, 60, rows=(start, size))
        for offset in range(0, n, pt):
            sl = slice(offset, min(offset+pt, n))
            logits = []
            for j, matrix in enumerate(matrices):
                z = torch.nn.functional.linear(states[j, sl].to(device), matrix)
                if cap:
                    z = torch.tanh(z / cap) * cap
                z = z.float()
                if j == 0:
                    top = z.topk(min(2, size), dim=1).values
                    best[sl] = torch.cat((best[sl], top), dim=1).topk(2, dim=1).values
                peak, idx = z.max(dim=1)
                wins[j, sl] = torch.where(peak > peaks[j, sl], idx+start, wins[j, sl])
                peaks[j, sl] = torch.maximum(peak, peaks[j, sl])
                logits.append(z)
            a, b = logits
            za, zb = a.logsumexp(-1).double(), b.logsumexp(-1).double()
            delta = (a.softmax(-1)*(a-b)).sum(-1, dtype=torch.float64)
            prev = sums[0, sl]
            merged = torch.logaddexp(prev, za)
            mean[sl] = mean[sl]*(prev-merged).exp() + delta*(za-merged).exp()
            sums[0, sl] = merged
            sums[1, sl] = torch.logaddexp(sums[1, sl], zb)
        del matrices, matrix
        if progress:
            progress(start+size, vocab)
    kl = mean + sums[1] - sums[0]
    if not torch.isfinite(kl).all() or kl.min().item() < -1e-4:
        raise ValueError("Invalid full-prompt KL")
    return kl.clamp_min(0).cpu(), (wins[0] == wins[1]).cpu(), (best[:, 0]-best[:, 1]).cpu(), vocab


def _heads(w, states, head, cap, device, *, vt=8192, pt=2048, progress=None):
    """Stage 06 only. Match _head while sharing each BF16 teacher logit tile."""
    vocab = w.store.entries[head].shape[0]
    n, lanes = len(states[0]), len(states)
    sums = torch.full((lanes, n), -torch.inf, dtype=torch.float64, device=device)
    peaks = torch.full((lanes, n), -torch.inf, dtype=torch.float32, device=device)
    wins = torch.zeros((lanes, n), dtype=torch.long, device=device)
    best = torch.full((n, 2), -torch.inf, dtype=torch.float32, device=device)
    mean = torch.zeros((lanes-1, n), dtype=torch.float64, device=device)
    for start in range(0, vocab, vt):
        size = min(vt, vocab-start)
        matrices = w.pair(head, 60, rows=(start, size))
        for offset in range(0, n, pt):
            sl = slice(offset, min(offset+pt, n))
            for j, state in enumerate(states):
                z = torch.nn.functional.linear(state[sl].to(device), matrices[min(j, 1)])
                if cap:
                    z = torch.tanh(z / cap) * cap
                z = z.float()
                if j == 0:
                    top = z.topk(min(2, size), dim=1).values
                    best[sl] = torch.cat((best[sl], top), dim=1).topk(2, dim=1).values
                peak, idx = z.max(dim=1)
                wins[j, sl] = torch.where(peak > peaks[j, sl], idx+start, wins[j, sl])
                peaks[j, sl] = torch.maximum(peak, peaks[j, sl])
                normalizer = z.logsumexp(-1).double()
                if j == 0:
                    # One teacher logit/probability tile for every candidate.
                    a, prob = z, z.softmax(-1)
                    prev = sums[0, sl]
                    merged = torch.logaddexp(prev, normalizer)
                    previous, current = (prev-merged).exp(), (normalizer-merged).exp()
                else:
                    delta = (prob*(a-z)).sum(-1, dtype=torch.float64)
                    mean[j-1, sl] = mean[j-1, sl]*previous + delta*current
                    sums[j, sl] = torch.logaddexp(sums[j, sl], normalizer)
            sums[0, sl] = merged
            del a, prob, z
        del matrices
        if progress:
            progress(start+size, vocab)
    kl = mean + sums[1:] - sums[0]
    if not torch.isfinite(kl).all() or kl.min().item() < -1e-4:
        raise ValueError("Invalid full-prompt KL")
    gap = (best[:, 0]-best[:, 1]).cpu()
    return [(row.clamp_min(0).cpu(), (wins[0] == winner).cpu(), gap, vocab)
            for row, winner in zip(kl, wins[1:], strict=True)]


def _windows(layout, window, safe):
    # Keep screening and final benchmark attention masks and chunk sizes aligned.
    capacity = 512 if safe else 2048
    for spans in layout.batches(capacity):
        chunk = capacity if len(spans)>1 or spans[0][1] <= 1024 else (
            (256 if safe else 1024) if window else (64 if safe else 256))
        yield spans, chunk


def _layer_scores(w, d, config, states, layout, device, label, safe, *, guard=False):
    from capture_dense31 import Gemma4TextDecoderLayer, Gemma4TextRotaryEmbedding, Gemma4RMSNorm

    width = config.hidden_size
    pos = torch.arange(data.LIMIT, device=device).unsqueeze(0)
    rope = Gemma4TextRotaryEmbedding(config, device=device)
    stub = torch.empty((1, 1, width), device=device, dtype=d.bf)
    angles = {t: rope(stub, pos, t) for t in set(config.layer_types)}
    scores = torch.empty(layout.ids.numel(), dtype=torch.float32, device=device)
    drift = []
    for i, kind in enumerate(config.layer_types):
        disk_guard.check()
        blocks = _blocks(w, d, config, i, device, Gemma4TextDecoderLayer)
        window = config.sliding_window if kind == "sliding_attention" else None
        # A 15k x 15k mask (and its 32 attention heads) is never materialized.
        for spans, chunk in _windows(layout, window, safe):
            for offset, errors in _forward(blocks, states, spans, angles[kind], pos, window, chunk):
                scores[offset:offset+len(errors)] = errors
        del blocks
        errors = scores.cpu().double()
        if not torch.isfinite(errors).all():
            raise ValueError(f"Non-finite hidden NMSE in layer {i}")
        if guard:
            if not (i+1)%10:
                print(f"Refine · fixed validation · {label} · layer {i+1}/{len(config.layer_types)}",flush=True)
            continue
        dev, report = (errors[m].mean().item() for m in (~layout.report, layout.report))
        drift.append((dev, report))
        print(f"{label} KL · layer {i+1}/60 · 128k + 128k · selection NMSE {dev:.6g}", flush=True)
    w.begin()
    for j, v in enumerate(w.pair(d.pre+"norm.weight", 60)):
        norm = Gemma4RMSNorm(width, eps=config.rms_norm_eps).to(device, d.bf)
        norm.weight.copy_(v)
        for tile in states[j].split(2048):
            tile.copy_(norm(tile.to(device)))
    return drift


def _summary(sets, hashes, layout, values, drift, w, device):
    from .quant_report import _error, _metrics

    def summarize(split, mask):
        def metrics(m):
            return _metrics(values, m & mask)
        groups = {key: metrics(layout.tags == i) for i, key in enumerate(data.QUOTAS)}
        return dict(input_set=f"{data.VERSION}.{split}", token_ids_sha256=hashes[split],
                    sequences=len(sets[split]), sequence_length=data.LIMIT, input_tokens=data.BUDGET,
                    metrics=metrics(mask), by_group=groups, first_token=metrics(layout.first),
                    tool_call_body=metrics(layout.calls), long_context_8192_plus=metrics(layout.late))

    result = summarize("REPORT", layout.report)
    result.update(schema=2, measured_utc=datetime.now(timezone.utc).isoformat(),
                  source_files=sorted({e.file.name for e in w.store.entries.values()}),
                  source_dtype="BF16", device=str(device),
                  evaluation="Gemma4 BF16 source vs GGML-dequantized BF16, all causal prompt positions v1",
                  benchmark=dict(version=data.VERSION, tokens_per_split=data.BUDGET,
                      max_context=data.LIMIT, group_input_tokens=data.QUOTAS,
                      scored="All next tokens including template and tools, excluding initial BOS and padding",
                      first_token="first predicted token after BOS",
                      tools="BFCL reference function names and arguments, no tool execution",
                      sources={k:dict(dataset=r, revision=v, path=p, sha256=h)
                               for k,(r,v,p,h) in data.SOURCES.items()},
                      gov_report_prefix_bytes=data.GOV_BYTES),
                  selection=summarize("SELECTION", ~layout.report),
                  weight_error=_error(w.sums.sum(0)), shared=w.report(60),
                  layers=[dict(w.report(i), hidden_state_nmse=rep, selection_hidden_state_nmse=dev)
                          for i,(dev,rep) in enumerate(drift)])
    return result


def _score(path, label, job, device, safe):
    import dense31 as d
    from capture_dense31 import Gemma4TextConfig
    from .quant_report import _Weights

    config = Gemma4TextConfig(**json.loads((d.cfg/"config.json").read_bytes())["text_config"])
    if (config.num_kv_shared_layers or config.hidden_size_per_layer_input
            or config.max_position_embeddings < data.LIMIT or len(config.layer_types) != 60):
        raise ValueError("Unsupported Gemma 4 31B prompt benchmark configuration")
    config._attn_implementation = "sdpa"
    sets, hashes = job.benchmark
    layout = Layout(sets)
    head = d.pre + "embed_tokens.weight"
    w = _Weights(path, device)
    w.safe = safe
    print(f"Bench · {label} · 전체 프롬프트 · 선정 128,000 + 보고 128,000 · 장문 15,000 · BFCL", flush=True)
    with _storage(job, len(layout.ids), config.hidden_size, device, d.bf, safe) as states:
        _embed(w, states, layout.ids, head, device)
        drift = _layer_scores(w, d, config, states, layout, device, label, safe)
        def progress(done, vocab):
            if done % 32768 == 0 or done == vocab:
                print(f"Bench · {label} · logits {done:,}/{vocab:,}", flush=True)
                disk_guard.check()
        values = _head(w, states, head, config.final_logit_softcapping, device,
                       vt=4096 if safe else 8192, pt=512 if safe else 2048, progress=progress)
        w.end(60)
        del states
    result = _summary(sets, hashes, layout, values, drift, w, device)
    result["benchmark"]["small_tiles"] = bool(safe)
    _check_result(job, result)
    for split, item in (("selection", result["selection"]), ("report", result)):
        m = item["metrics"]
        print(f"Bench · {label} · {split} KL {m['kl_divergence']:.7f} · P95 {m['kl_p95']:.6f} · "
              f"top-1 {m['top1_agreement_pct']:.2f}% ({m['top1_matches']:,}/{m['positions']:,}) · "
              f"long KL {item['by_group']['long']['kl_divergence']:.5f} · "
              f"tool call KL {item['tool_call_body']['kl_divergence']:.5f}", flush=True)
    return result


@torch.inference_mode()
def matched_parent(path, job, parent, candidate):
    """Repeat 05 when its attention and vocabulary tiling is different or unknown."""
    safe = candidate["benchmark"]["small_tiles"]
    if type(safe) is not bool:
        raise ValueError("Invalid stage 06 benchmark geometry")
    if (parent["benchmark"].get("small_tiles") is safe
            and parent["device"] == candidate["device"]):
        return parent
    print("RCO · 05 전체 입력 재평가 · 06과 동일한 배치 및 어휘 분할 사용", flush=True)
    return _score(path, "parent_05", job, torch.device(candidate["device"]), safe)


@torch.inference_mode()
def score(path, label, job):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    safe = device.type == "cuda" and device_room(device) < 7*GIB
    try:
        return _score(path, label, job, device, safe)
    except torch.cuda.OutOfMemoryError:
        if safe or device.type != "cuda":
            raise
    # Leave the exception scope before freeing failed tensors and retrying the same prompts.
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print("Bench · VRAM 부족 · 동일 토큰으로 작은 배치 재시도", flush=True)
    return _score(path, label, job, device, True)
