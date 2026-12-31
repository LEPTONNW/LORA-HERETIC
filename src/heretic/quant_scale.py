# SPDX-License-Identifier: AGPL-3.0-or-later
"""A single post-GSQ pass of end-to-end forward KL at fixed GGML codes."""
from __future__ import annotations

import hashlib
import math
import os
import time
from collections import Counter
from contextlib import nullcontext

import torch

from .quant_block import NAMES, Packed, lion_step
from .quant_kl import ModelKL, STEPS, WINDOWS_PER_PASS, kl_adjoint, normalize_logits
from .quant_pipeline import Transfers, recoverable, release
from .quant_sampling import GIB, device_room, host_room
from .quant_teacher import TeacherCache
from .memory_tiers import try_buffer

LR = .001


def _refine_room(model):
    """Check physical headroom as well as the allocator's reusable capacity."""
    device = model.device
    free, _ = torch.cuda.mem_get_info(device)
    idle = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if free < 8*GIB and idle >= GIB:
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(device)
    return min(device_room(device, 85 if model.safe else 90), max(0, free - GIB//2))


def _refine_plan(model, remaining, *, backward=False):
    # A window holds activations and vocabulary scores. The microbatch
    # separately bounds attention scratch while a layer stays resident.
    if model.device.type != "cuda":
        return remaining, 1 if model.safe else WINDOWS_PER_PASS, False
    room = _refine_room(model)
    limits = ((16, 16), (8, 8), (6, 4), (4, 2), (0, 1))
    count = min(remaining, next(n for gib, n in limits if room >= gib*GIB))
    prefetch = not model.safe and room >= 8*GIB and model.prefetch_ok()
    width = 1 if model.safe or room < 8*GIB else WINDOWS_PER_PASS
    if backward and prefetch and room >= 16*GIB:
        width = 4
    return count, min(width, count), prefetch


def _layer_log(step, phase, first, stop, count, steps=STEPS):
    from .quant_resume import progress
    last = 0.

    def report(layer, layers):
        nonlocal last
        # Live positions are cheap pipe messages. They never advance the checkpoint.
        progress(phase="Refine", done=step-1, total=steps,
                 detail=f"{phase} {first+1}-{stop}/{count} · {layer}/{layers}")
        now = time.monotonic()
        if layer not in (1, layers) and layer % 10 and now - last < 5:
            return
        last = now
        print(f"Refine · {phase} · step {step}/{steps} · windows {first+1}-{stop}/{count} · "
              f"layer {layer}/{layers}", flush=True)
    return report


def _packed(reader):
    import dense31 as d
    for i in range(60):
        paths = d.paths(i)
        for local in NAMES.values():
            if local in paths:
                key = paths[local]
                t = reader.tensors[reader.names[key]]
                yield (i, local, Packed.from_tensor(t, d.hdr[key]["shape"], d.gguf.GGML_QUANT_SIZES))


def _forward(model, i, x, weights, gains, width):
    apply = model._load_layer(i, prepared=weights, gains=gains)
    return torch.cat([apply(x[start:start+width], slice(start, start+width))
                      for start in range(0, len(x), width)])


@torch.enable_grad()
def _backward(model, i, x, weights, gains, width, adjoint):
    # Only this block and one microbatch need an autograd graph. Replay
    # precisely the gains used on the forward pass, before the Lion update.
    for gain in gains.values():
        gain.requires_grad_()
    apply = model._load_layer(i, prepared=weights, gains=gains)
    previous = torch.empty_like(adjoint)
    totals = {name: torch.zeros_like(v) for name, v in gains.items()}
    for start in range(0, len(x), width):
        span = slice(start, start+width)
        inp = x[span].detach().requires_grad_()
        out = apply(inp, span)
        dx, *dg = torch.autograd.grad(out, (inp, *gains.values()), adjoint[span],
                                      retain_graph=span.stop < len(x))
        previous[span] = dx
        for name, grad in zip(gains, dg, strict=True):
            totals[name].add_(grad)
        del out, inp, dx, dg
    return previous, totals


class ResidualSpill:
    """A single, disposable backward-pass buffer. Only one residual is read at a time."""
    def __init__(self, path):
        self.path = path
        self.metadata = {}

    def __setitem__(self, index, tensor):
        from .disk_guard import check
        check()
        data = tensor.contiguous().view(torch.uint8).view(-1)
        with self.path.open("wb" if not self.metadata else "ab") as f:
            self.metadata[index] = f.tell(), tensor.shape, tensor.dtype
            # A failed full-sized host allocation must not be repeated just
            # to write the same tensor. Stage at most 8 MiB at a time.
            for part in data.split(8 << 20):
                raw = memoryview(part.cpu().numpy())
                if f.write(raw) != len(raw):
                    raise OSError("Short SSD residual write")

    def pop(self, index):
        offset, shape, dtype = self.metadata.pop(index)
        out = torch.empty(shape, dtype=dtype)
        with self.path.open("rb") as f:
            f.seek(offset)
            if f.readinto(memoryview(out.view(torch.uint8).numpy()).cast("B")) != out.nbytes:
                raise EOFError("Short SSD residual read")
        return out


class ResidualHistory:
    """Retain immutable layer inputs until their backward pass, one tier per input."""

    def __init__(self, gpu, host, spill, used):
        self.gpu, self.host, self.used = gpu, host, used
        self.memory = {}
        self.disk = ResidualSpill(spill) if spill else None

    def __setitem__(self, i, value):
        # Forward creates a fresh output. Keeping the input costs no extra copy.
        if value.is_cuda and value.nbytes <= self.gpu:
            self.memory[i] = value.detach()
            self.gpu -= value.nbytes
            self.used.add("vram")
            return
        host = None
        if self.disk is None or value.nbytes <= self.host:
            host = try_buffer(value.cpu) if self.disk else value.cpu()
        if host is not None:
            self.memory[i] = host
            self.host -= value.nbytes
            self.used.add("ram")
            return
        self.used.add("ssd")
        self.disk[i] = value

    def pop(self, i):
        return self.memory.pop(i) if i in self.memory else self.disk.pop(i)


@torch.no_grad()
def gradients(model, indices, teacher, params, *, prefetch, width, logs=None, weights=None,
              observed=None, storage=None):
    """Stage one layer ahead without round-tripping resident inputs through RAM."""
    inputs = [torch.as_tensor(a[indices], device=model.device, dtype=torch.long) for a in model.training]
    model.prepare_inputs(*inputs)
    if int(model.used.sum()) != len(teacher):
        raise ValueError("Scale KL positions differ from RCO")
    layers = range(model.cfg.num_hidden_layers)
    incoming = ResidualHistory(*(storage or (0, 0, None, set())))
    pipeline = Transfers(model.device, 1)

    def load(i, upload, *, reverse=False):
        if not prefetch:
            upload = lambda x: x.to(model.device)
        weights = model.read_layer(i, (), upload=upload if prefetch else None)
        gains = {name: upload(p.detach()) for name, p in params[i].items()}
        saved = incoming.pop(i) if reverse else None
        if reverse and not saved.is_cuda:
            saved = upload(saved)
        return weights, gains, saved

    with (pipeline if prefetch else nullcontext(pipeline)) as pipe:
        x = model.x
        for i, payload in pipe.layers(layers, load):
            if logs:
                logs[0](i+1, len(layers))
            with pipe.lane(0):
                y = _forward(model, i, x, payload[0], payload[1], width)
            incoming[i] = x
            pipe.join()
            x = y
            del y, payload

        ref = normalize_logits(teacher.to(model.device, dtype=torch.float32))
        factors = None
        if weights is not None:
            factors = torch.tensor(weights, device=model.device, dtype=torch.float32)
            factors = factors.repeat_interleave(len(teacher)//len(indices))
        loss, seed = kl_adjoint(model.norm(x[model.used]), model.head, model.cap, ref,
                                row_weights=factors, observations=observed)
        del ref
        if not math.isfinite(loss):
            raise ValueError("Non-finite scale KL loss")
        with torch.enable_grad():
            hidden = x.detach().requires_grad_()
            adjoint, = torch.autograd.grad(model.norm(hidden[model.used]), hidden, seed)
        del x, hidden, seed

        def backward(i, upload):
            return load(i, upload, reverse=True)

        result = {}
        for i, payload in pipe.layers(reversed(layers), backward):
            if logs:
                logs[1](len(layers)-i, len(layers))
            with pipe.lane(0):
                adjoint, local = _backward(model, i, payload[2], payload[0], payload[1], width, adjoint)
                result[i] = {name: g.cpu() for name, g in local.items()}
            pipe.join()
            del payload, local
    return loss, result


def _domain_weights(labels):
    """Retain a quarter for code. Balance the other seven topics independently."""
    counts = Counter(labels)
    if "code" not in counts or len(counts) < 2:
        raise ValueError("Incomplete refinement domains")
    targets = {k: .25 if k == "code" else .75/(len(counts)-1) for k in counts}
    return [len(labels)*targets[k]/counts[k] for k in labels]


def train_step(model, indices, teacher, params, rows, *, refine_step=None, accumulation=None, log_span=None):
    from .quant_refine_attention import extent, LONG_UNITS
    # Budget for all saved decoder inputs, not just the currently loaded layer.
    per_window = (model.cfg.num_hidden_layers * model.cfg.hidden_size *
                  model.training[0].shape[1] * torch.empty((), dtype=model.dtype).element_size())
    reserve = sum(p.numel()*p.element_size() for layer in params.values() for p in layer.values())
    percent = 85 if model.safe else 90
    # Allow both vocabulary distributions, two prefetched layers and backward
    # scratch to coexist with the history. Never raise the allocator limit.
    workspace = 16*GIB + 2*reserve
    gpu = max(0, device_room(model.device, percent)-workspace) if model.device.type == "cuda" else 0
    from .bf16_cache import prioritize
    windows = min(16, len(indices)) if refine_step is not None else len(indices)
    demand = max(0, windows*per_window-gpu) + 2*reserve + GIB
    host = max(0, prioritize(demand, lambda: host_room(percent)) - 2*reserve - GIB)
    available = gpu + host
    spill = getattr(model, "spill_file", None)
    aligned = getattr(model, "prompt_mix", False)
    minimum = LONG_UNITS if aligned else 4
    chunk = min(len(indices), max(1, available // per_window))
    if spill and available < min(len(indices), minimum)*per_window:
        chunk = min(len(indices), 1 if model.safe else 4)
    used = set()
    width = 1 if model.safe else WINDOWS_PER_PASS
    prefetch = refine_step is None and model.prefetch_ok()
    if prefetch and device_room(model.device) >= 16*GIB:
        width = min(4, chunk)
    total, start, retries = 0., 0, 0
    labels = [model.refine_domains[i] for i in indices] if getattr(model, "refine_domains", None) else []
    if accumulation is not None:
        offset, full_count, weights = accumulation
    else:
        offset, full_count = 0, len(indices)
        weights = _domain_weights(labels) if labels else None
    log_offset, log_count = log_span or (offset, full_count)
    domain_sum = Counter()
    chunk_limit = chunk
    while start < len(indices):
        if refine_step is not None:
            chunk, width, prefetch = _refine_plan(model, min(chunk_limit, len(indices)-start), backward=True)
        if aligned:
            chunk = extent(model, indices[start:], max(1,chunk//2))
            if labels[start] == "long":
                prefetch, width = False, 1
        stop = min(len(indices), start+chunk)
        logs = None if refine_step is None else tuple(
            _layer_log(refine_step, phase, log_offset+start, log_offset+stop, log_count, getattr(model, "refine_steps", STEPS))
            for phase in ("FWD", "BWD"))
        observed = []
        options = dict(weights=weights[start:stop], observed=observed) if labels else {}
        vram = gpu
        if gpu:
            vram = min(gpu, max(0, device_room(model.device, percent)-workspace))
        tiers = set()
        try:
            loss, partial = gradients(model, indices[start:stop], teacher[start*rows:stop*rows],
                                      params, prefetch=prefetch, width=width, logs=logs,
                                      storage=(vram, host, spill, tiers), **options)
        except (MemoryError, RuntimeError) as exc:
            terminal = (model.safe if aligned and labels[start]=="long" else
                        not prefetch and width == 1 and chunk == 1)
            if not recoverable(exc) or (terminal and not vram and (not spill or not host)):
                raise
        else:
            if not tiers.issubset(used):
                used.update(tiers)
                print("GGUF · scale KL · residuals · " + " + ".join(
                    k.upper() for k in ("vram","ram","ssd") if k in used), flush=True)
            # Every window has LEN/stride scored positions, even in chat mode.
            fraction = (stop-start)/full_count
            for i, layer in partial.items():
                for name, g in layer.items():
                    p = params[i][name]
                    if offset+start == 0:
                        p.grad = g.mul_(fraction)
                    else:
                        p.grad.add_(g, alpha=fraction)
            total += loss*fraction
            if labels:
                values = observed[0].view(stop-start, rows).mean(1).tolist()
                for key, value in zip(labels[start:stop], values, strict=True):
                    domain_sum[key] += value
            start = stop
            del partial
            continue
        # Outside the exception handler so the failed graph has been released.
        release(model)
        # Retry without retaining device inputs. Only force disk if the
        # smallest host-backed attempt has itself failed.
        if terminal and not vram and spill:
            host = 0
        else:
            host = min(host, max(0, host_room(85) - 2*reserve - GIB))
        gpu = 0
        if "ssd" in tiers:
            used.add("ssd")
        prefetch, width, chunk = False, 1, max(1, chunk//2)
        chunk_limit = chunk
        retries += 1
        print(f"GGUF · scale KL · memory pressure · retry {start+1} with {chunk} window(s)", flush=True)
    if "ssd" in used:
        with spill.open("wb"):
            pass
    stats = dict(kl=total, windows_per_chunk=chunk, microbatch=width, prefetch=prefetch,
                 residuals="+".join(k for k in ("vram","ram","ssd") if k in used), retries=retries)
    if labels:
        counts = Counter(labels)
        stats.update(domain_kl={k: domain_sum[k]/n for k, n in counts.items()}, domain_windows=dict(counts))
        print("Refine · calibration KL · " + " · ".join(
            f"{k} {v:.5f}" for k, v in stats["domain_kl"].items()), flush=True)
    return stats


def _state_path(job, step):
    return job.path(f"scale{step%2}.bin")


def _checkpoint(job, params, moments, history, signature, stage=None):
    from .disk_guard import save_tensors
    step = len(history)
    path = _state_path(job, step)
    tensors = {f"{label}.{i}.{name}": p for label, state in (("gain",params), ("moment",moments))
               for i, layer in state.items() for name, p in layer.items()}
    checksum = save_tensors(job, path, tensors)
    job.save(stage or f"scale KL {step}/{STEPS}", scale_progress=dict(history=history, signature=signature,
                                                              sha256=checksum))


def _restore(job, shapes, signature):
    from safetensors.torch import load_file
    progress = job.state.get("scale_progress")
    saved = None
    history = []
    if progress:
        history = list(progress["history"])
        if (signature != progress["signature"] or not 0 < len(history) <= STEPS or
                [row["step"] for row in history] != list(range(1, len(history)+1))):
            raise ValueError("Scale optimizer checkpoint does not match the joint winner")
        from .disk_guard import payload
        path = payload(job, _state_path(job, len(history)))
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != progress["sha256"]:
                raise ValueError("Damaged scale optimizer checkpoint")
        saved = load_file(str(path), device="cpu")

    params, moments = {}, {}
    for i, name, shape in shapes:
        for label, state, initial in (("gain",params,1.), ("moment",moments,0.)):
            if saved is None:
                value = torch.full(shape, initial, dtype=torch.float32)
            else:
                value = saved.pop(f"{label}.{i}.{name}").clone()
                if value.shape != shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
                    raise ValueError("Invalid saved scale tensor")
            state.setdefault(i, {})[name] = value
    if saved:
        raise ValueError("Unexpected scale optimizer keys")
    return params, moments, history


def _build_reference(model, cache, indices, step, base=0, full_count=None):
    """Only commit successful pieces, in schedule order, to the original cache slot."""
    from .quant_refine_attention import extent
    write = cache.writer(indices, pieces=True)
    if write is None:
        raise ValueError("Unknown BF16 reference batch")
    offset, limit = 0, len(indices)
    try:
        while offset < len(indices):
            chunk, width, prefetch = _refine_plan(model, min(limit, len(indices)-offset))
            long = False
            if getattr(model,"prompt_mix",False):
                chunk = extent(model,indices[offset:],max(1,chunk//2))
                long = model.refine_domains[indices[offset]] == "long"
                if long:
                    prefetch, width = False, 1
            stop = offset+chunk
            report = _layer_log(step, "BF16", base+offset, base+stop, full_count or len(indices),
                                getattr(model, "refine_steps", STEPS))
            print(f"Refine · BF16 · {chunk} windows · microbatch {width} · prefetch {prefetch}", flush=True)
            try:
                logits = model.teacher_logits(indices[offset:stop], prefetch=prefetch,
                                              width=width, notify=report)
            except (MemoryError, RuntimeError) as exc:
                if not recoverable(exc) or (model.safe if long else not prefetch and chunk == 1):
                    raise
            else:
                write(logits)
                del logits
                offset = stop
                continue
            # Drop the failed traceback before clearing the allocator. Do not
            # rewind the writer or recompute earlier successful windows.
            release(model)
            limit = max(1, chunk//2)
            print(f"Refine · BF16 · retry window {offset+1} with up to {limit} windows", flush=True)
    finally:
        model.source_head = None


def _teacher_span(model, cache, batch, step, start, count):
    teacher = cache.read(batch)
    if teacher is not None:
        return teacher, True
    _build_reference(model, cache, batch, step, start, count)
    teacher = cache.read(batch)
    if teacher is None:
        raise ValueError("Failed to verify rolling BF16 reference")
    return teacher, False


def _accumulate(model, cache, job, params, indices, step, signature, span):
    """Commit partial gradients, keeping one teacher extent and one Lion update per step."""
    from safetensors.torch import load_file
    from . import disk_guard

    key = [*signature, step, span]
    previous = job.state.get("refine_partial")
    parts = []
    flat = {f"{i}.{name}": p for i, layer in params.items() for name, p in layer.items()}
    if previous:
        parts = list(previous["parts"])
        if previous["key"] != key or not 0 < len(parts)*span < len(indices):
            raise ValueError("Partial gradient schedule changed")
        path = disk_guard.payload(job, job.path(f"refine-grad{len(parts)%2}.bin"))
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != previous["sha256"]:
                raise ValueError("Damaged partial refinement gradients")
        saved = load_file(str(path), device="cpu")
        if flat.keys() != saved.keys():
            raise ValueError("Partial refinement matrices changed")
        for name, p in flat.items():
            g = saved.pop(name)
            if g.shape != p.shape or g.dtype != p.dtype or not torch.isfinite(g).all():
                raise ValueError("Invalid partial refinement tensor")
            p.grad = g.clone()
        del saved, g
        model.safe |= any(p["retries"] for p in parts)

    labels = [model.refine_domains[i] for i in indices]
    # Aligned prompts already carry the benchmark proportions in their positions.
    weights = [1.]*len(labels) if getattr(model,"prompt_mix",False) else _domain_weights(labels)
    for start in range(len(parts)*span, len(indices), span):
        disk_guard.check()
        begin = time.monotonic()
        batch = indices[start:start+span]
        print(f"Refine · step {step}/{model.refine_steps} · windows {start+1}-{start+len(batch)}/{len(indices)}",
              flush=True)
        teacher, hit = _teacher_span(model, cache, batch, step, start, len(indices))
        part = train_step(model, batch, teacher, params, cache.rows, refine_step=step,
                          accumulation=(start, len(indices), weights[start:start+span]))
        del teacher
        part.update(cache_hit=hit, seconds=time.monotonic()-begin)
        parts.append(part)
        if start+len(batch) < len(indices):
            path = job.path(f"refine-grad{len(parts)%2}.bin")
            digest = disk_guard.save_tensors(job, path, {k:p.grad for k,p in flat.items()})
            job.save(f"refine {step-1}/{model.refine_steps} · {start+len(batch)}/{len(indices)}",
                     refine_partial=dict(key=key, parts=list(parts), sha256=digest))

    counts = Counter(labels)
    by_topic = {k: math.fsum(p["domain_kl"].get(k, 0)*p["domain_windows"].get(k, 0)
                             for p in parts)/n for k,n in counts.items()}
    stats = dict(parts[-1], domain_kl=by_topic, domain_windows=dict(counts),
                 kl=math.fsum(p["kl"] for p in parts), retries=sum(p["retries"] for p in parts),
                 seconds=round(sum(p["seconds"] for p in parts), 3),
                 cache_hits=sum(p["cache_hit"] for p in parts), partial_batches=len(parts))
    return stats, all(p["cache_hit"] for p in parts)


def _joint_step(model, cache, indices, params, step, span):
    """Accumulate every chunk before a single Lion update, even on the last short chunk."""
    parts = []
    for start in range(0, len(indices), span):
        batch = indices[start:start+span]
        teacher = None if cache.rolling else cache.read(batch)
        hit = teacher is not None
        print(f"GGUF · scale KL {step}/{STEPS} · windows {start+1}-{start+len(batch)}/{len(indices)}"
              f" · {'RCO cache' if hit else 'BF16'}", flush=True)
        if not hit:
            # Generate only this batch. Without space for a full cache, it is
            # consumed immediately, avoiding a second corpus-sized disk write.
            model.teacher_cache = None if cache.rolling else cache
            captured = []
            def keep_latest(logits):
                captured[:] = [logits.to(dtype=torch.bfloat16, device="cpu")]
            model.prepare_batch(batch, capture=keep_latest if cache.rolling else None)
            model.ref = None
            model.capture = None
            model.teacher_cache = None
            if model.defer_teacher:
                model.source_head = None
            teacher = captured.pop() if cache.rolling else cache.read(batch)
            if teacher is None:
                raise ValueError("Could not verify rebuilt RCO teacher")
        stats = train_step(model, batch, teacher, params, cache.rows,
                           accumulation=(start, len(indices), None))
        del teacher
        parts.append(dict(stats, cache_hit=hit))
    hits = sum(p["cache_hit"] for p in parts)
    return dict(parts[-1], kl=math.fsum(p["kl"] for p in parts),
                retries=sum(p["retries"] for p in parts), partial_batches=len(parts),
                cache_hits=hits), hits == len(parts)


def _step_summary(parts, index, step, length, rows):
    """Report one weighted mean of pre-update losses, not a held-out evaluation."""
    updates = [u for part in parts for u in part["updates"]]
    n = sum(u["windows"] for u in updates)
    counts = sum((Counter(u["domain_windows"]) for u in updates), Counter())
    if sum(counts.values()) != n:
        raise ValueError("Incomplete refinement domain statistics")
    by_topic = {k: math.fsum(u["domain_kl"].get(k, 0)*u["domain_windows"].get(k, 0)
                             for u in updates)/count for k, count in counts.items()}
    hits = sum(p["cache_hit"] for p in parts)
    return dict(step=index+1, global_step=step, updates=updates, update_count=len(updates),
                lr=updates[0]["lr"], last_six_lr=updates[0]["lr"]*.5,
                kl_scope="calibration_pre_update_mean", tokens=n*length, positions=n*rows,
                kl=math.fsum(u["kl"]*u["windows"] for u in updates)/n,
                domain_windows=dict(counts), domain_kl=by_topic, partial_batches=len(parts),
                retries=sum(p["retries"] for p in parts), cache_hits=hits, cache_hit=hits==len(parts),
                seconds=round(math.fsum(p["seconds"] for p in parts), 3))


def _train_updates(model, cache, job, schedule, shapes, segment, signature):
    """Two independent Lion updates per teacher extent. Commit moments and gains together."""
    from . import disk_guard
    from .quant_resume import progress

    start, count, rate = segment
    span, updates = schedule["cache_windows"], schedule["updates_per_step"]
    batches = schedule["batches"][start:start+count]
    extents = updates//2
    if (span < 2 or updates < 2 or updates % 2 or count*extents > STEPS or len(batches) != count
            or any(len(b) != span*extents for b in batches)):
        raise ValueError("Invalid refinement update schedule")
    signature = [*signature, "lion-pairs-v1", span, updates]
    params, moments, saved = _restore(job, shapes, signature)
    if len(saved) > count*extents or any(len(p["updates"]) != 2 for p in saved):
        raise ValueError("Invalid refinement update checkpoint")
    model.safe = any(p["retries"] for p in saved)
    model.adaptive = True
    steps = model.refine_steps
    history = []
    for index, indices in enumerate(batches):
        step = start+index+1
        weights = _domain_weights([model.refine_domains[i] for i in indices])
        for slot in range(extents):
            ordinal = index*extents+slot
            if ordinal < len(saved):
                continue
            disk_guard.check()
            begin = time.monotonic()
            base = slot*span
            teacher, hit = _teacher_span(model, cache, indices[base:base+span], step, base, len(indices))
            pair = []
            for half, (lo, hi) in enumerate(((0, span//2), (span//2, span))):
                pos, end = base+lo, base+hi
                number = 2*ordinal+half
                lr = rate * (1 - .9*number/(count*updates-1))
                print(f"Refine · step {step}/{steps} · Lion {2*slot+half+1}/{updates} · "
                      f"windows {pos+1}-{end}/{len(indices)} · LR {lr:.7f}", flush=True)
                # Reset accumulation for each update. Only the log offset is step-wide.
                part = train_step(model, indices[pos:end], teacher[lo*cache.rows:hi*cache.rows],
                                  params, cache.rows, refine_step=step,
                                  accumulation=(0, hi-lo, weights[pos:end]), log_span=(pos, len(indices)))
                for i in params:
                    late = i >= model.cfg.num_hidden_layers-6
                    lion_step(params[i], moments[i], lr*.5 if late else lr)
                pair.append(dict(part, lr=lr, last_six_lr=lr*.5, windows=hi-lo))
            del teacher
            saved.append(dict(step=ordinal+1, global_step=step, updates=pair, cache_hit=hit,
                              retries=sum(p["retries"] for p in pair), seconds=time.monotonic()-begin))
            stage = (f"refine {step}/{steps}" if slot+1 == extents else
                     f"refine {step-1}/{steps} · {base+span}/{len(indices)}")
            _checkpoint(job, params, moments, saved, signature, stage)
        stats = _step_summary(saved[index*extents:(index+1)*extents], index, step,
                              model.training[0].shape[1], cache.rows)
        history.append(stats)
        progress(phase="Refine", done=step, total=steps)
        print(f"GGUF · scale KL {step}/{steps} · calibration loss (pre-update) "
              f"{stats['kl']:.6f} nats · mean of {updates} updates · "
              f"{stats['positions']:,} positions / {stats['tokens']:,} tokens · {stats['seconds']:.1f}s",
              flush=True)
    return params, history


def _train(model, cache, job, schedule, shapes, *, segment=None):
    steps = job.state.get("refine_steps", STEPS) if segment else STEPS
    start_step, count, rate = segment or (0, STEPS, LR)
    signature = [job.state["digest"], cache.signature, rate, count]
    if segment:
        signature.extend([start_step, job.state.get("code_digest")])
        # Only the older paired optimizer updates before the whole step is read.
        if schedule.get("updates_per_step", 1) > 1:
            return _train_updates(model, cache, job, schedule, shapes, segment, signature)
    params, moments, history = _restore(job, shapes, signature)
    model.safe = any(row["retries"] for row in history)
    model.adaptive = True
    if len(history) > count:
        raise ValueError("Invalid scale checkpoint length")
    print(f"GGUF · scale KL · {start_step+len(history)}/{steps} · {len(shapes)} matrices · "
          f"{len(cache.digests)} cached teacher batches", flush=True)
    for index, indices in enumerate(schedule["batches"][start_step:start_step+count]):
        if index < len(history):
            continue
        start = time.monotonic()
        if not segment and schedule.get("cache_windows"):
            stats, hit = _joint_step(model, cache, indices, params, index+1, schedule["cache_windows"])
        elif segment and schedule.get("cache_windows"):
            stats, hit = _accumulate(model, cache, job, params, indices, start_step+index+1,
                                     signature, schedule["cache_windows"])
            job.state.pop("refine_partial", None)
        else:
            teacher = cache.read(indices)
            hit = teacher is not None
            print(f"GGUF · scale KL {start_step+index+1}/{steps} · "
                  f"{'RCO cache' if hit else 'BF16'} · forward + backward", flush=True)
            if not hit:
                print(f"GGUF · scale KL · rebuilding BF16 reference {start_step+index+1}/{steps}", flush=True)
                if segment:
                    _build_reference(model, cache, indices, start_step+index+1)
                else:
                    model.teacher_cache = cache
                    model.prepare_batch(indices)
                    model.ref = None
                    if model.defer_teacher:
                        model.source_head = None
                teacher = cache.read(indices)
                if teacher is None:
                    raise ValueError("Could not verify rebuilt RCO teacher")
            stats = train_step(model, indices, teacher, params, cache.rows,
                               refine_step=start_step+index+1 if segment else None)
            del teacher
        # Scale-only Lion, no updates before every chunk has backpropagated.
        lr = rate * (1 - .9*index/max(1, count-1))
        high = job.state.get("block_recipe")
        if high:
            from .quant_high import TAIL_LR, TAIL_BOUND, TAIL
        protected = high or getattr(model, "refine_domains", None)
        factor = TAIL_LR if high else .5
        for i in params:
            late = protected and i >= model.cfg.num_hidden_layers-(TAIL if high else 6)
            lion_step(params[i], moments[i], lr*factor if late else lr)
            if high and late:
                with torch.no_grad():
                    for gain in params[i].values():
                        gain.clamp_(1-TAIL_BOUND, 1+TAIL_BOUND)
        if protected:
            stats.update(last_six_lr=lr*factor)
        if segment and schedule.get("updates_per_step") == 1:
            stats["update_count"] = 1
        if segment and "guard_sha256" in schedule:
            from . import quant_refine_guard as guard
            label = f"step {start_step+index+1}/{steps}"
            before = history[-1]["guard"]["retained"] if history else job.guard_before
            if schedule["guard_sha256"] != job.state["kl_calibration"]["guard"]["sha256"]:
                raise ValueError("Fixed validation signature changed")
            proposed = guard.measure(job,model.reader,params,label)
            stats["guard"] = guard.decision(before,proposed,label)
            if not stats["guard"]["accepted"]:
                # The last sealed slot contains both scale gains and Lion momentum.
                # Before step one, _restore initializes identity gains and zero momentum.
                del params, moments
                params, moments, _ = _restore(job,shapes,signature)
            stats["seconds"] = round(time.monotonic()-start,3)
        # step stays segment-local for checkpoint compatibility. This is the
        # objective before the Lion update, not a score of the repacked file.
        stats.update(step=index+1, global_step=start_step+index+1,
                     kl_scope="calibration_pre_update", lr=lr, cache_hit=hit, positions=len(indices)*cache.rows,
                     tokens=len(indices)*model.training[0].shape[1],
                     seconds=stats.get("seconds", round(time.monotonic()-start, 3)))
        history.append(stats)
        stage = f"refine {start_step+index+1}/{steps}" if segment else None
        if not segment:
            _checkpoint(job, params, moments, history, signature)
        else:
            _checkpoint(job, params, moments, history, signature, stage)
            from .quant_resume import guard_point, progress
            guard_point(stats)
            progress(phase="Refine", done=start_step+index+1, total=steps)
        print(f"GGUF · scale KL {start_step+index+1}/{steps} · calibration loss (pre-update) "
              f"{stats['kl']:.6f} nats · {stats['positions']:,} positions / {stats['tokens']:,} tokens · "
              f"teacher {'cached' if hit else 'rebuilt'} · {stats['seconds']:.1f}s", flush=True)
    return params, history


def _apply(parent, scratch, reader, params, *, frozen=()):
    """Stream one GGUF from the sealed winner, replacing only scale fields."""
    import dense31 as d
    parent.seek(0)
    scratch.seek(0)
    patches = []
    for i, local, block in _packed(reader):
        if (i, local) in frozen:
            continue  # copy() streams the original bytes without repacking scales.
        tensor = reader.tensors[reader.names[d.paths(i)[local]]]
        patches.append((int(tensor.data_offset), block, params[i][local]))

    def copy(count):
        from .disk_guard import check
        while count:
            check()
            chunk = parent.read(min(count, 16*2**20))
            if not chunk:
                raise EOFError("Short joint GGUF")
            scratch.write(chunk)
            count -= len(chunk)

    for offset, block, gain in sorted(patches, key=lambda item: item[0]):
        if parent.tell() > offset:
            raise ValueError("Overlapping scale tensors")
        copy(offset-parent.tell())
        updated = block.scaled(gain)
        scratch.write(memoryview(updated.data).cast("B"))
        parent.seek(block.data.nbytes, os.SEEK_CUR)
        del updated
    size = os.fstat(parent.fileno()).st_size
    copy(size-parent.tell())
    scratch.flush()
    os.fsync(scratch.fileno())
    if os.fstat(scratch.fileno()).st_size != size:
        raise ValueError("Scale refinement changed the payload size")


def refine_scales(parent, scratch, job):
    from .quant_calibration import kl_schedule
    from .quant_report import _Weights

    start = time.monotonic()
    schedule = kl_schedule(job.state["kl_calibration"], STEPS)
    if job.state.get("kl_adjacent", {}).get("schedule", schedule) != schedule:
        raise ValueError("Post-GSQ calibration must match RCO")
    reader = _Weights(parent, torch.device("cpu"))
    shapes = [(i, name, block.data.shape[:2]) for i, name, block in _packed(reader)]
    model = ModelKL(reader, {}, job.kl_data, schedule["position_stride"], schedule.get("chat_positions"),
                    defer_teacher=True)
    if set(i for i, _, _ in shapes) != set(range(model.cfg.num_hidden_layers)):
        raise ValueError("Missing decoder layer for scale refinement")
    cache = TeacherCache(job, schedule, model.cfg.vocab_size)
    params, history = _train(model, cache, job, schedule, shapes)
    del model
    _apply(parent, scratch, reader, params)
    return dict(recipe=job.state["scale_kl_recipe"], steps=len(history), optimizer="Lion",
                parameter="one gain per GGML decoder projection block", frozen="codes, formats, tied embedding",
                matrices=len(shapes), gains=sum(math.prod(shape) for _, _, shape in shapes),
                lr=LR, gain_bounds=[.95, 1.05], kl_direction="source || gguf", history=history,
                cache_hits=sum(row["cache_hit"] for row in history), teacher_bytes=cache.size,
                teacher="BF16 capped logits, full vocabulary, FP32 log_softmax",
                calibration_sha256=schedule["sha256"], tokens=sum(row["tokens"] for row in history),
                positions=sum(row["positions"] for row in history), seconds=round(time.monotonic()-start, 3))
