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
        raw = memoryview(tensor.contiguous().view(torch.uint8).numpy()).cast("B")
        with self.path.open("wb" if not self.metadata else "ab") as f:
            self.metadata[index] = f.tell(), tensor.shape, tensor.dtype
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


@torch.no_grad()
def gradients(model, indices, teacher, params, *, prefetch, width, logs=None, weights=None, observed=None):
    """Offload residuals to RAM, stage one layer ahead in both directions."""
    inputs = [torch.as_tensor(a[indices], device=model.device, dtype=torch.long) for a in model.training]
    model.prepare_inputs(*inputs)
    if int(model.used.sum()) != len(teacher):
        raise ValueError("Scale KL positions differ from RCO")
    layers = range(model.cfg.num_hidden_layers)
    incoming = ResidualSpill(model.spill_path) if getattr(model, "spill_path", None) else {}
    pipeline = Transfers(model.device, 1)

    def load(i, upload, *, reverse=False):
        if not prefetch:
            upload = lambda x: x.to(model.device)
        weights = model.read_layer(i, (), upload=upload if prefetch else None)
        gains = {name: upload(p.detach()) for name, p in params[i].items()}
        saved = upload(incoming.pop(i)) if reverse else None
        return weights, gains, saved

    with (pipeline if prefetch else nullcontext(pipeline)) as pipe:
        x = model.x
        for i, payload in pipe.layers(layers, load):
            if logs:
                logs[0](i+1, len(layers))
            with pipe.lane(0):
                y = _forward(model, i, x, payload[0], payload[1], width)
            incoming[i] = x.cpu()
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


def train_step(model, indices, teacher, params, rows, *, refine_step=None, accumulation=None):
    # Budget for all saved decoder inputs, not just the currently loaded layer.
    per_window = (model.cfg.num_hidden_layers * model.cfg.hidden_size *
                  model.training[0].shape[1] * torch.empty((), dtype=model.dtype).element_size())
    reserve = sum(p.numel()*p.element_size() for layer in params.values() for p in layer.values())
    available = host_room(85 if model.safe else 90) - 2*reserve - GIB
    spill = getattr(model, "spill_file", None)
    model.spill_path = spill if spill and available < min(len(indices), 4)*per_window else None
    chunk = min(len(indices), max(1, available // per_window))
    if model.spill_path:
        chunk = min(len(indices), 1 if model.safe else 4)
        print(f"GGUF · RAM 부족 · SSD residuals · {chunk} window(s)", flush=True)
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
    domain_sum = Counter()
    chunk_limit = chunk
    while start < len(indices):
        if refine_step is not None:
            chunk, width, prefetch = _refine_plan(model, min(chunk_limit, len(indices)-start), backward=True)
        stop = min(len(indices), start+chunk)
        logs = None if refine_step is None else tuple(
            _layer_log(refine_step, phase, offset+start, offset+stop, full_count, getattr(model, "refine_steps", STEPS))
            for phase in ("FWD", "BWD"))
        observed = []
        options = dict(weights=weights[start:stop], observed=observed) if labels else {}
        try:
            loss, partial = gradients(model, indices[start:stop], teacher[start*rows:stop*rows],
                                      params, prefetch=prefetch, width=width, logs=logs, **options)
        except (MemoryError, RuntimeError) as exc:
            if not recoverable(exc) or (not prefetch and width == 1 and chunk == 1 and (not spill or model.spill_path)):
                raise
        else:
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
        if spill:
            model.spill_path = spill
        prefetch, width, chunk = False, 1, max(1, chunk//2)
        chunk_limit = chunk
        retries += 1
        print(f"GGUF · scale KL · memory pressure · retry {start+1} with {chunk} window(s)", flush=True)
    if model.spill_path:
        with model.spill_path.open("wb"):
            pass
    stats = dict(kl=total, windows_per_chunk=chunk, microbatch=width, prefetch=prefetch,
                 residuals="ssd" if model.spill_path else "ram", retries=retries)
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
    write = cache.writer(indices, pieces=True)
    if write is None:
        raise ValueError("Unknown BF16 reference batch")
    offset, limit = 0, len(indices)
    try:
        while offset < len(indices):
            chunk, width, prefetch = _refine_plan(model, min(limit, len(indices)-offset))
            stop = offset+chunk
            report = _layer_log(step, "BF16", base+offset, base+stop, full_count or len(indices),
                                getattr(model, "refine_steps", STEPS))
            print(f"Refine · BF16 · {chunk} windows · microbatch {width} · prefetch {prefetch}", flush=True)
            try:
                logits = model.teacher_logits(indices[offset:stop], prefetch=prefetch,
                                              width=width, notify=report)
            except (MemoryError, RuntimeError) as exc:
                if not recoverable(exc) or (not prefetch and chunk == 1):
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
    weights = _domain_weights(labels)
    for start in range(len(parts)*span, len(indices), span):
        disk_guard.check()
        begin = time.monotonic()
        batch = indices[start:start+span]
        print(f"Refine · step {step}/{model.refine_steps} · windows {start+1}-{start+len(batch)}/{len(indices)}",
              flush=True)
        teacher = cache.read(batch)
        hit = teacher is not None
        if not hit:
            _build_reference(model, cache, batch, step, start, len(indices))
            teacher = cache.read(batch)
            if teacher is None:
                raise ValueError("Failed to verify rolling BF16 reference")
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


def _train(model, cache, job, schedule, shapes, *, segment=None):
    steps = job.state.get("refine_steps", STEPS) if segment else STEPS
    start_step, count, rate = segment or (0, STEPS, LR)
    signature = [job.state["digest"], cache.signature, rate, count]
    if segment:
        signature.extend([start_step, job.state.get("code_digest")])
    params, moments, history = _restore(job, shapes, signature)
    model.safe = any(row["retries"] for row in history)
    model.adaptive = True
    if len(history) > count:
        raise ValueError("Invalid scale checkpoint length")
    print(f"GGUF · scale KL · {start_step+len(history)}/{steps} · {len(shapes)} matrices · "
          f"{len(cache.digests)} RCO batches available", flush=True)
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
        for i in params:
            late = getattr(model, "refine_domains", None) and i >= model.cfg.num_hidden_layers-6
            lion_step(params[i], moments[i], lr*.5 if late else lr)
        if getattr(model, "refine_domains", None):
            stats.update(last_six_lr=lr*.5)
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
            from .quant_resume import progress
            progress(phase="Refine", done=start_step+index+1, total=steps)
        print(f"GGUF · scale KL {start_step+index+1}/{steps} · calibration loss (pre-update) "
              f"{stats['kl']:.6f} nats · {stats['positions']:,} positions / {stats['tokens']:,} tokens · "
              f"teacher {'cached' if hit else 'rebuilt'} · {stats['seconds']:.1f}s", flush=True)
    return params, history


def _apply(parent, scratch, reader, params):
    """Stream one GGUF from the sealed winner, replacing only scale fields."""
    import dense31 as d
    parent.seek(0)
    scratch.seek(0)
    patches = []
    for i, local, block in _packed(reader):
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
