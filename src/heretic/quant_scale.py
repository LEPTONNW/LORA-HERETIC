# SPDX-License-Identifier: AGPL-3.0-or-later
"""A single post-GSQ pass of end-to-end forward KL at fixed GGML codes."""
from __future__ import annotations

import hashlib
import math
import os
import time
from contextlib import nullcontext

import torch

from .quant_block import NAMES, Packed, lion_step
from .quant_kl import ModelKL, STEPS, WINDOWS_PER_PASS, kl_adjoint, normalize_logits
from .quant_pipeline import Transfers, recoverable, release
from .quant_sampling import GIB, device_room, host_room
from .quant_teacher import TeacherCache

LR = .001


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


@torch.no_grad()
def gradients(model, indices, teacher, params, *, prefetch, width):
    """Offload residuals to RAM, stage one layer ahead in both directions."""
    inputs = [torch.as_tensor(a[indices], device=model.device, dtype=torch.long) for a in model.training]
    model.prepare_inputs(*inputs)
    if int(model.used.sum()) != len(teacher):
        raise ValueError("Scale KL positions differ from RCO")
    layers = range(model.cfg.num_hidden_layers)
    incoming = {}
    pipeline = Transfers(model.device, 1)

    def load(i, upload, *, reverse=False):
        if not prefetch:
            upload = lambda x: x.to(model.device)
        weights = model.read_layer(i, (), upload=upload)
        gains = {name: upload(p.detach()) for name, p in params[i].items()}
        saved = upload(incoming.pop(i)) if reverse else None
        return weights, gains, saved

    with (pipeline if prefetch else nullcontext(pipeline)) as pipe:
        x = model.x
        for i, payload in pipe.layers(layers, load):
            with pipe.lane(0):
                y = _forward(model, i, x, payload[0], payload[1], width)
            incoming[i] = x.cpu()
            pipe.join()
            x = y
            del y, payload

        ref = normalize_logits(teacher.to(model.device, dtype=torch.float32))
        loss, seed = kl_adjoint(model.norm(x[model.used]), model.head, model.cap, ref)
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
            with pipe.lane(0):
                adjoint, local = _backward(model, i, payload[2], payload[0], payload[1], width, adjoint)
                result[i] = {name: g.cpu() for name, g in local.items()}
            pipe.join()
            del payload, local
    return loss, result


def train_step(model, indices, teacher, params, rows):
    # Budget for all saved decoder inputs, not just the currently loaded layer.
    per_window = (model.cfg.num_hidden_layers * model.cfg.hidden_size *
                  model.training[0].shape[1] * torch.empty((), dtype=model.dtype).element_size())
    reserve = sum(p.numel()*p.element_size() for layer in params.values() for p in layer.values())
    available = host_room(85 if model.safe else 90) - 2*reserve - GIB
    chunk = min(len(indices), max(1, available // per_window))
    width = 1 if model.safe else WINDOWS_PER_PASS
    prefetch = model.prefetch_ok()
    if prefetch and device_room(model.device) >= 16*GIB:
        width = min(4, chunk)
    total, start, retries = 0., 0, 0
    while start < len(indices):
        stop = min(len(indices), start+chunk)
        try:
            loss, partial = gradients(model, indices[start:stop], teacher[start*rows:stop*rows],
                                      params, prefetch=prefetch, width=width)
        except (MemoryError, RuntimeError) as exc:
            if not recoverable(exc) or (not prefetch and width == 1 and chunk == 1):
                raise
        else:
            # Every window has LEN/stride scored positions, even in chat mode.
            fraction = (stop-start)/len(indices)
            for i, layer in partial.items():
                for name, g in layer.items():
                    p = params[i][name]
                    if start == 0:
                        p.grad = g.mul_(fraction)
                    else:
                        p.grad.add_(g, alpha=fraction)
            total += loss*fraction
            start = stop
            del partial
            continue
        # Outside the exception handler so the failed graph has been released.
        release(model)
        prefetch, width, chunk = False, 1, max(1, chunk//2)
        retries += 1
        print(f"GGUF · scale KL · memory pressure · retry {start+1} with {chunk} window(s)", flush=True)
    return dict(kl=total, windows_per_chunk=chunk, microbatch=width, prefetch=prefetch, retries=retries)


def _state_path(job, step):
    return job.path(f"scale{step%2}.bin")


def _checkpoint(job, params, moments, history, signature):
    from safetensors.torch import save_file
    step = len(history)
    path = _state_path(job, step)
    tensors = {f"{label}.{i}.{name}": p for label, state in (("gain",params), ("moment",moments))
               for i, layer in state.items() for name, p in layer.items()}
    save_file(tensors, str(path))
    with path.open("r+b") as f:
        os.fsync(f.fileno())
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    job.save(f"scale KL {step}/{STEPS}", scale_progress=dict(history=history, signature=signature,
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
        path = _state_path(job, len(history))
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


def _train(model, cache, job, schedule, shapes):
    signature = [job.state["digest"], cache.signature, LR, STEPS]
    params, moments, history = _restore(job, shapes, signature)
    model.safe = any(row["retries"] for row in history)
    model.adaptive = True
    print(f"GGUF · scale KL · {len(history)}/{STEPS} · {len(shapes)} matrices · "
          f"{len(cache.digests)} RCO batches available", flush=True)
    for index, indices in enumerate(schedule["batches"]):
        if index < len(history):
            continue
        start = time.monotonic()
        teacher = cache.read(indices)
        hit = teacher is not None
        print(f"GGUF · scale KL {index+1}/{STEPS} · "
              f"{'RCO cache' if hit else 'BF16'} · forward + backward", flush=True)
        if not hit:
            print(f"GGUF · scale KL · rebuilding BF16 reference {index+1}/{STEPS}", flush=True)
            model.teacher_cache = cache
            model.prepare_batch(indices)
            model.ref = None
            if model.defer_teacher:
                model.source_head = None
            teacher = cache.read(indices)
            if teacher is None:
                raise ValueError("Could not verify rebuilt RCO teacher")
        stats = train_step(model, indices, teacher, params, cache.rows)
        del teacher
        # Scale-only Lion, no updates before every chunk has backpropagated.
        lr = LR * (1 - .9*index/max(1, STEPS-1))
        for i in params:
            lion_step(params[i], moments[i], lr)
        stats.update(step=index+1, lr=lr, cache_hit=hit, positions=len(indices)*cache.rows,
                     tokens=len(indices)*model.training[0].shape[1], seconds=round(time.monotonic()-start, 3))
        history.append(stats)
        _checkpoint(job, params, moments, history, signature)
        print(f"GGUF · scale KL {index+1}/{STEPS} · KL {stats['kl']:.6f} · "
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
        while count:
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
