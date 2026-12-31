# SPDX-License-Identifier: AGPL-3.0-or-later
"""Refine an issued ARA GGUF without changing the layout or the input files."""
from __future__ import annotations

import hashlib
import math
import os
import time
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import torch

from . import disk_guard
from .bf16_cache import prioritize
from .memory_tiers import try_buffer
from .quant_block import NAMES
from .quant_calibration import kl_schedule
from .quant_codes import SPECS, expand, repack
from .quant_guard import metrics_vector, score_vector
from .quant_kl import ModelKL, STEPS
from .quant_report import _Weights, quality_report, report_line
from .quant_refine_mix import (RECIPE as MIX_RECIPE, RECIPES as MIX_RECIPES,
                               ACCUMULATED, LION_PAIRS, UNIQUE, MODES, PER_STEP)
from .quant_pipeline import recoverable, release
from .quant_sampling import GIB, device_room, host_room
from .quant_resume import progress
from .quant_scale import LR, _apply, _packed, _train, _refine_room
from .quant_selection import _publish_bytes, comparable
from .quant_teacher import TeacherCache

RECIPE = "refine-iq-v1"
EXPANDED = "refine-iq-v2"
ROUND = 8
HALF = ROUND // 2
PATIENCE = 2
LAYERS = 6
FRACTION = 16
FULL_IQ_LAYERS = 12
FULL_IQ_FRACTION = 8
LEGACY_PAIRED_LR = .003
# Keep the existing precision and sign bits even for mixed IQ/K layouts.
VECTOR_KINDS = {kind for kind, (_, width) in SPECS.items() if width > 1}


def _frozen(job):
    policy = job.state.get("ara_protection") if job is not None else None
    return frozenset(map(tuple, policy["matrices"])) if policy else frozenset()


def _verify_frozen(original, candidate, frozen):
    """Verify the selected GGUF payload against the initial input, across all rounds."""
    import dense31 as d
    from .quant_budget import _PROJECTIONS

    roles = {path + ".weight": role for role, path in _PROJECTIONS.items()}
    expected = {f"blk.{i}.{roles[local]}.weight" for i, local in frozen}

    def fingerprints(path):
        tensors = {}
        for tensor in d.gguf.GGUFReader(path).tensors:
            if tensor.name in expected:
                digest = hashlib.sha256(memoryview(tensor.data).cast("B")).digest()
                tensors[tensor.name] = (tensor.tensor_type, tuple(tensor.shape), digest)
        if tensors.keys() != expected:
            raise ValueError("GGUF에서 ARA 보호 대상 행렬을 찾을 수 없습니다.")
        return tensors

    if fingerprints(original) != fingerprints(candidate):
        raise ValueError("ARA 보호 행렬이 입력 GGUF와 다릅니다. 저장을 중단합니다.")
    print(f"Refine · ARA · {len(frozen)} protected matrices verified", flush=True)


@contextmanager
def _vram_phase(label):
    """Keep benchmark and optimizer pools separate, including on resume."""
    if not torch.cuda.is_available():
        yield
        return
    import gc
    from .quant_memory import _snapshot

    device = torch.device("cuda:0")
    previous = torch.cuda.get_per_process_memory_fraction(device)
    try:
        budget = _snapshot(device)
        limit = budget.allowance(90)
        if limit <= torch.cuda.memory_allocated(device):
            raise torch.cuda.OutOfMemoryError("Refine: no room within the current GPU memory budget")
        # An explicit allocator limit lets the smaller-batch retry run even
        # when the driver would otherwise keep allocating in shared memory.
        torch.cuda.set_per_process_memory_fraction(min(previous, limit/budget.total), device)
        print(f"Refine · {label} · CUDA limit {limit/GIB:.2f} GiB · "
              f"free {torch.cuda.mem_get_info(device)[0]/GIB:.2f} GiB", flush=True)
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(previous, device)
        torch.cuda.synchronize(device)
        gc.collect()
        torch.cuda.empty_cache()


def _check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"GGUF checksum mismatch: {path.name}")


def _rank(quality, selection=True):
    return score_vector(metrics_vector(quality, selection=selection))


def better(new, old):
    """Require an actual KL decrease without trading away tail, top-1 or layer fidelity."""
    return (all(math.isfinite(x) for x in (*new, *old)) and new[0] < old[0]
            and new[1] < old[1] and all(a <= b for a, b in zip(new[2:], old[2:], strict=True)))


def _code_safe(new, old, *, selection=True):
    def code_scores(quality):
        return (quality["selection"] if selection else quality)["by_group"]["code"]
    a, b = code_scores(new), code_scores(old)
    return (a["positions"] == b["positions"] > 0 and a["kl_divergence"] <= b["kl_divergence"]
            and a["top1_matches"] >= b["top1_matches"])


def _targets(quality, count=LAYERS):
    # Prefer places where the residual error increases, not just the deepest layers.
    errors = [layer["selection_hidden_state_nmse"] for layer in quality["layers"]]
    return sorted(range(len(errors)), key=lambda i: (
        errors[i] - (errors[i-1] if i else 0.), errors[i]), reverse=True)[:count]


@torch.no_grad()
def _choose(table, source, power):
    # Per-code weighted least squares using the diagonal input second moment.
    # Never promote a neighbor that makes the plain reconstruction error worse.
    diff = (table.float() - source[:, None, :].float()).square_()
    raw = diff.sum(-1)
    loss = diff.mul_(power[:, None, :]).sum(-1)
    loss.masked_fill_(raw > raw[:, :1], torch.inf)
    # Column zero is the original, so ties always preserve the code.
    return loss.argmin(1).to(torch.uint8)


@torch.no_grad()
def _adjust(block, reference, power, fraction=FRACTION):
    """Decode neighbors only for the highest-error blocks in bounded row tiles."""
    kind = block.kind.name
    width = SPECS[kind][1]
    rows, cols = block.shape
    if power.numel() != cols or tuple(reference.shape) != (rows, cols):
        raise ValueError("Mismatched projection dimensions")
    if not torch.isfinite(power).all():
        raise ValueError("Invalid activation statistics")
    tile = max(1, (1 << 20) // cols)
    changed = examined = 0
    for start in range(0, rows, tile):
        disk_guard.check()
        data = block.data[start:start+tile].copy()
        part = replace(block, data=data, shape=(len(data), cols))
        teacher = reference[start:start+len(data)].to(power.device).float()
        error = (part.decode().to(power.device) - teacher).square_().mul_(power)
        scores = error.reshape(-1, block.width).sum(1)
        indices = scores.topk(max(1, scores.numel()//fraction)).indices
        cpu = indices.cpu().numpy()
        raw = data.reshape(-1, data.shape[-1])
        focus = replace(block, data=raw[cpu, None, :], shape=(len(cpu), block.width))
        target = teacher.reshape(-1, block.width)[indices].reshape(-1, width)
        weight = power.reshape(-1, block.width)[indices % data.shape[1]].reshape(-1, width)
        options = expand(focus, power.device)
        selected = _choose(options, target, weight)
        changed += int(torch.count_nonzero(selected))
        examined += selected.numel()
        # repack() preserves the original scales when gain == 1.
        updates = repack(focus, selected, torch.ones((len(cpu), 1)))
        raw[cpu] = updates.data[:, 0]
        yield start, data, changed, examined


@torch.no_grad()
def _projection_sums(model, indices, matrices, *, legacy=False, offset=0, total=None, step=None):
    """One bounded forward pass. Keep sums private until every layer has succeeded."""
    sums, samples = {}, {}

    def observe(i, layer):
        def capture(key):
            def before(module, args):
                x = args[0].detach().reshape(-1, args[0].shape[-1])
                if legacy:  # Preserve the original two-window recipe exactly.
                    sums[key] = x.float().square_().mean(0)
                    return
                energy = x.float().square_().sum(0)
                if key in sums:
                    sums[key].add_(energy)
                else:
                    sums[key] = energy
                samples[key] = samples.get(key, 0) + len(x)
            return before
        for name, _ in matrices.get(i, ()):
            layer.get_submodule(name.removesuffix(".weight")).register_forward_pre_hook(
                capture(f"{i}.{name}"))

    model.projection_observer = observe
    try:
        inputs = [torch.as_tensor(a[indices], device=model.device, dtype=torch.long) for a in model.training]
        model.prepare_inputs(*inputs)
        x, model.x = model.x, None
        for i in range(max(matrices)+1):
            if total is not None and (i == 0 or (i+1)%10 == 0 or i == max(matrices)):
                disk_guard.check()
                progress(phase="Refine", done=step-1, total=model.refine_steps,
                         detail=f"IQ {offset+1}-{offset+len(indices)}/{total} · {i+1}/{max(matrices)+1}")
            if model.safe:
                x = model.layer(i, x, width=1)
            else:
                x = model.layer(i, x)
        expected = {f"{i}.{name}" for i, group in matrices.items() for name, _ in group}
        if sums.keys() != expected or (not legacy and any(samples[k] != inputs[0].numel() for k in expected)):
            raise ValueError("Incomplete microbatch IQ statistics")
        return {k: v.cpu() for k, v in sums.items()}
    finally:
        model.projection_observer = None
        model.x = None


def _iq_powers(model, indices, matrices, job, step):
    """Resume a full IQ sweep with only per-channel sums, never a second logits cache."""
    from safetensors.torch import load_file

    from .quant_refine_attention import extent
    size = getattr(model, "units_per_step", PER_STEP)
    if len(indices) != size or len(set(indices)) != size:
        raise ValueError("Expected one complete IQ calibration batch")
    shapes = {f"{i}.{name}": block.shape[1] for i, group in matrices.items() for name, block in group}
    key = [job.state["digest"], job.state["kl_calibration"]["sha256"], step, indices, shapes]
    previous = job.state.get("iq_progress")
    sums = {}
    done = slot = 0
    if previous:
        done, slot = previous["done"], previous["slot"]
        if previous["key"] != key or not 0 < done <= len(indices) or slot not in (0, 1):
            raise ValueError("IQ calibration schedule changed")
        path = disk_guard.payload(job, job.path(f"iq-power{slot}.bin"))
        _check(path, previous["sha256"])
        # Do not hold a mapping of the file when this slot is reused on Windows.
        sums = {k: t.clone() for k, t in load_file(str(path), device="cpu").items()}
        if sums.keys() != shapes.keys() or any(
                t.shape != (shapes[k],) or t.dtype != torch.float32 or not torch.isfinite(t).all()
                for k, t in sums.items()):
            raise ValueError("Invalid IQ calibration statistics")

    limit = 125
    length = model.training[0].shape[1]
    while done < len(indices):
        disk_guard.check()
        count = min(limit, len(indices)-done)
        if model.device.type == "cuda":
            # Budget hidden input, output and concatenation, masks, plus attention scratch.
            gpu_window = length*(model.cfg.hidden_size*8 + length*4)
            gpu_count = (_refine_room(model)-3*GIB)//gpu_window
            count = min(count, max(1, gpu_count))
            if not (isinstance(model.head, torch.Tensor) and model.head.is_cuda):
                # CPU lookup holds the gathered and scaled BF16 embeddings briefly.
                unit = length*model.cfg.hidden_size*4
                room = prioritize(count*unit+GIB//2, lambda: host_room(85 if model.safe else 90))
                cpu_count = (room-GIB//2)//unit
                count = min(count, max(1, cpu_count))
        count = extent(model,indices[done:],count)
        print(f"Refine · IQ calibration · {done+1}-{done+count}/{len(indices)} windows", flush=True)
        try:
            part = _projection_sums(model, indices[done:done+count], matrices,
                                    offset=done, total=len(indices), step=step)
        except (MemoryError, RuntimeError) as exc:
            if not recoverable(exc) or (model.safe and (count == 1 or
                    (getattr(model, "prompt_mix", False) and model.refine_domains[indices[done]] == "long"))):
                raise
        else:
            for k, value in part.items():
                if k in sums:
                    sums[k].add_(value)
                else:
                    sums[k] = value
            done += count
            slot = 1-slot
            digest = disk_guard.save_tensors(job, job.path(f"iq-power{slot}.bin"), sums)
            job.save(f"refine {step-1}/{model.refine_steps} · IQ {done}/{len(indices)}",
                     iq_progress=dict(key=key, done=done, slot=slot, sha256=digest))
            continue
        release(model)
        limit = max(1, count//2)
        print(f"Refine · IQ · retry window {done+1} with up to {limit} windows", flush=True)
    return sums


@torch.no_grad()
def _codes(model, path, output, indices, targets, *, job=None, step=None):
    """Collect channel power from training windows only. Write a private proposal."""
    import dense31 as d

    matrices = {}
    frozen = _frozen(job)
    for i, name, block in _packed(model.reader):
        if i in targets and (i, name) not in frozen and block.kind.name in VECTOR_KINDS:
            matrices.setdefault(i, []).append((name, block))
    full = job is not None
    legacy = not full and len(indices) == 2
    tokens = len(indices)*model.training[0].shape[1]
    print(f"Refine · IQ · layers {sorted(matrices)} · {tokens:,} tokens", flush=True)
    if not matrices:
        sums = {}
    elif full:
        sums = _iq_powers(model, indices, matrices, job, step)
    else:
        sums = _projection_sums(model, indices, matrices, legacy=legacy)
    details = []
    with path.open("rb") as source, output.open("w+b") as dest:
        while chunk := source.read(16 << 20):
            disk_guard.check()
            dest.write(chunk)
        for i, group in matrices.items():
            for name, block in group:
                key = d.paths(i)[name]
                tensor = model.reader.tensors[model.reader.names[key]]
                power = sums.pop(f"{i}.{name}").to(model.device)
                if not legacy:
                    power.div_(tokens)
                teacher = (model.reader.mapped(key) if isinstance(model.reader, _PagedWeights)
                           else d.read(key, "cpu"))
                dest.seek(int(tensor.data_offset))
                fraction = FULL_IQ_FRACTION if full else FRACTION
                for start, data, changed, examined in _adjust(block, teacher, power, fraction):
                    dest.write(memoryview(data).cast("B"))
                del teacher
                details.append(dict(layer=i, matrix=name, changed=changed, examined=examined,
                                    windows=len(indices), tokens=tokens))
            print(f"Refine · IQ · {i+1}/60 · {sum(r['changed'] for r in details):,} codes", flush=True)
        dest.flush()
        os.fsync(dest.fileno())
    model.projection_observer = None
    if path.stat().st_size != output.stat().st_size:
        raise ValueError("IQ patch changed GGUF length")
    return details


class _PagedEmbedding:
    """Read the tied head in vocabulary slices. No persistent decoded embedding copy."""
    def __init__(self, reader, key, teacher):
        self.reader, self.key, self.teacher = reader, key, teacher
        self.entry = reader.store.entries[key]
        self.shape = self.entry.shape

    def __len__(self):
        return self.shape[0]

    def _slice(self, start, count):
        if self.teacher:
            width = self.shape[1]
            batch = torch.empty((count, width), dtype=torch.bfloat16)
            with self.entry.reader() as file:
                file.seek(self.entry.offset + start*width*2)
                raw = memoryview(batch.view(torch.uint8).numpy()).cast("B")
                if file.readinto(raw) != len(raw):
                    raise EOFError("Short BF16 embedding read")
            return batch
        return self.reader.pair(self.key, 60, rows=(start, count), measure=False, student_only=True)[1]

    def split(self, size):
        for start in range(0, len(self), size):
            yield self._slice(start, min(size, len(self)-start))

    def __getitem__(self, ids):
        out = torch.empty((*ids.shape, self.shape[1]), dtype=torch.bfloat16)
        for group in (ids//4096).unique().tolist():
            start = group*4096
            mask = (ids >= start) & (ids < start+4096)
            out[mask] = self._slice(start, min(4096, len(self)-start))[ids[mask]-start]
        return out


class _PagedWeights(_Weights):
    def mapped(self, key):
        entry = self.store.entries[key]
        if entry.dtype != "BF16" or entry.length != math.prod(entry.shape)*2:
            raise ValueError("Unexpected ARA tensor layout")
        view = np.memmap(entry.file, offset=entry.offset, shape=entry.shape, mode="c", dtype=np.uint16)
        return torch.from_numpy(view).view(torch.bfloat16)

    def paged_head(self, key, teacher):
        import dense31 as d
        pages = _PagedEmbedding(self, key, teacher)
        device = torch.device(d.dev)
        size = math.prod(pages.shape)*2
        label = "BF16" if teacher else "GGUF"
        # Load slices directly into the final buffer. Never build a second
        # full-size embedding in RAM when the CPU is already short of space.
        if device.type == "cuda" and device_room(device) >= size + 16*GIB:
            def load():
                out = torch.empty(pages.shape, dtype=torch.bfloat16, device=device)
                for dst, src in zip(out.split(4096), pages.split(4096), strict=True):
                    dst.copy_(src)
                return out
            head = try_buffer(load)
            if head is not None:
                print(f"Refine · {label} embedding · VRAM {size/GIB:.2f} GiB", flush=True)
                return head
        print(f"Refine · {label} embedding · SSD · paged rows", flush=True)
        return pages


def _model(path, job, schedule):
    reader_type = _PagedWeights if prioritize(10*GIB, host_room) < 10*GIB else _Weights
    reader = reader_type(path, torch.device("cpu"))
    model = ModelKL(reader, {}, job.kl_data, schedule["position_stride"],
                    schedule.get("chat_positions"), defer_teacher=True, adaptive=True)
    model.refine_domains = schedule.get("domains")
    model.refine_steps = job.state.get("refine_steps", STEPS)
    if "guard_sha256" in schedule:
        from .quant_refine_attention import bind
        bind(model)
        model.units_per_step = len(schedule["batches"][0])
    return model


def _proposal(job, parent, schedule, start, quality):
    path = job.path("codes.part")
    if job.state.get("code_digest"):
        _check(path, job.state["code_digest"])
    else:
        before = time.monotonic()
        indices = schedule["batches"][start]
        sample = schedule["iq_batches"][start] if "iq_batches" in schedule else [indices[0], indices[-1]]
        model = _model(parent, job, schedule)
        if "updates_per_step" in schedule:
            if sample != indices:
                raise ValueError("IQ calibration must cover the full refinement step")
            frozen = _frozen(job)
            eligible = {i for i, name, block in _packed(model.reader)
                        if (i, name) not in frozen and block.kind.name in VECTOR_KINDS}
            order = _targets(quality, len(quality["layers"]))
            targets = [i for i in order if i in eligible][:FULL_IQ_LAYERS]
            details = _codes(model, parent, path, sample, targets, job=job, step=start+1)
        else:
            details = _codes(model, parent, path, sample, _targets(quality))
        del model
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        job.state.pop("iq_progress", None)
        job.save(code_digest=digest, code_stats=details, code_seconds=time.monotonic()-before)
    return path


def _fit(job, path, scratch, schedule, start, rate):
    from .project_paths import ROOT
    model = _model(path, job, schedule)
    model.spill_file = job.path("residuals.bin")
    cache = TeacherCache(job, schedule, model.cfg.vocab_size)
    if not schedule.get("rolling"):
        cache.reuse_across_jobs(ROOT / "cache" / "quant-refine")
    shapes = [(i, name, b.data.shape[:2]) for i, name, b in _packed(model.reader)]
    if len(shapes) != 410 or len({i for i, _, _ in shapes}) != 60:
        raise ValueError("Expected 60 Gemma 4 layers and 410 decoder projections")
    frozen = _frozen(job)
    if frozen:
        if not frozen.issubset((i, name) for i, name, _ in shapes):
            raise ValueError("ARA protection does not match the GGUF decoder")
        # Omit gains entirely. The frozen weights still participate in the forward
        # pass and propagate gradients to earlier layers without receiving updates.
        shapes = [s for s in shapes if s[:2] not in frozen]
    params, history = _train(model, cache, job, schedule, shapes, segment=(start, HALF, rate))
    with path.open("rb") as source, scratch.open("w+b") as target:
        _apply(source, target, model.reader, params, frozen=frozen)
        checksum = job.seal(target)
    return history, checksum


def _measure(path, tag, reference):
    begin = time.monotonic()
    with _vram_phase(tag):
        quality = quality_report(path, label=tag, reference=reference)
    print(f"Refine · {tag} · {report_line(quality)}", flush=True)
    return quality, round(time.monotonic()-begin, 3)


def _compatible(base, quality):
    if (not comparable(base, quality)
            or base["selection"]["token_ids_sha256"] != quality["selection"]["token_ids_sha256"]
            or base["selection"]["metrics"]["positions"] != quality["selection"]["metrics"]["positions"]):
        raise ValueError("Refinement validation set changed")


def _policy(records, initial_lr=LR):
    """Lower LR on a plateau. Only complete scale + code rounds consume patience."""
    rounds = [any(r["accepted"] for r in records[i:i+2]) for i in range(0, len(records)-1, 2)]
    plateau = len(rounds) >= PATIENCE and not any(rounds[-PATIENCE:])
    rate = initial_lr * .75**len(rounds) * .5**rounds.count(False)
    return plateau, rate * (.5 if len(records)%2 else 1.)


def refine(job, prior, tmp, *, embedded=None):
    """Resume from an immutable incumbent. Scratch is reusable only after the next commit."""
    import export31
    from .quantization import resolve_model

    state = job.state
    mix = state.get("kl_recipe")
    expanded = mix in MIX_RECIPES
    full_iq = mix in (LION_PAIRS, ACCUMULATED, MIX_RECIPE)
    initial_lr = LEGACY_PAIRED_LR if mix == LION_PAIRS else LR
    unique = full_iq or mix == UNIQUE
    recipe = {UNIQUE: "refine-iq-v3", LION_PAIRS: "refine-iq-v4", ACCUMULATED: "refine-iq-v5",
              MIX_RECIPE: "refine-iq-v6"}.get(mix, EXPANDED if expanded else RECIPE)
    total = state["refine_steps"] if expanded else STEPS
    if expanded and total not in MODES.values():
        raise ValueError("Invalid refinement length")
    original, record = resolve_model(prior["id"]) if embedded is None else (embedded, prior)
    if record != prior or state.get("refine_recipe", recipe) != recipe:
        raise ValueError("Refinement input or recipe changed")
    _check(original, prior["sha256"])
    # The parent may predate the current allocation policy. Check its actual layout.
    result = export31.inspect(original, prior["profile"], target_bpw=prior["target_bpw"],
                              existing_plan=prior["plan"])
    if result["plan"] != prior["plan"] or not math.isclose(result["actual_bpw"], prior["actual_bpw"]):
        raise ValueError("Recorded GGUF layout or BPW differs from source")
    schedule = kl_schedule(state["kl_calibration"], total)
    if mix == MIX_RECIPE:
        from . import quant_refine_guard as guard
        guard.validate(job)
    if expanded:
        if state["kl_calibration"]["recipe"] != state["kl_recipe"]:
            raise ValueError("Refinement data recipe differs from the checkpoint")
        epochs = schedule["epochs"]
        tokens = state["kl_calibration"]["tokens"]
        print(f"Refine · {total//ROUND} rounds · {total} steps · "
              f"{tokens:,} distinct-window tokens × {epochs} epoch(s) · {tokens*epochs:,} inputs", flush=True)
        if full_iq:
            print(f"Refine · Lion ×{schedule['updates_per_step']}/step · initial LR {initial_lr:g} · "
                  f"IQ {tokens*epochs//total:,} tokens · "
                  f"up to {FULL_IQ_LAYERS} layers · top {100/FULL_IQ_FRACTION:g}% blocks", flush=True)
    reference = {} if prioritize(10*GIB, host_room) >= 10*GIB else None
    if "refine_initial" not in state:
        print("Refine · ARA BF16 · baseline", flush=True)
        if embedded is None:
            base, elapsed = _measure(original, "baseline", reference)
        else:
            # The outer search already measured this exact sealed GGUF on both splits.
            from .quant_bench import _check_result
            base, elapsed = prior["quality"], 0.
            _check_result(job, base)
        job.save(f"refine 0/{total}", refine_recipe=recipe, refine_initial=base, refine_best=base,
                 baseline_seconds=elapsed, digest=prior["sha256"], refine_history=[])
    baseline = state["refine_initial"]
    history = list(state["refine_history"])
    if len(history)*HALF > total:
        raise ValueError("Refinement progress exceeds the selected step count")
    parent = job.path(state["slot"]+".part") if state["slot"] else original
    if parent != original:
        _check(parent, state["digest"])
    progress(phase="Prep", done=1, total=1)
    while len(history)*HALF < total:
        plateau, rate = _policy(history, initial_lr)
        if plateau and not expanded:
            break
        start = len(history)*HALF
        round_id = start//ROUND+1
        discrete = start % ROUND != 0
        tag = f"round-{round_id}-" + ("iq-scale" if discrete else "scale")
        incumbent = state["refine_best"]
        print(f"Refine · {tag} · LR {rate:.7f}", flush=True)
        slot = job.other()
        if expanded and parent == original and state.get("refine_last", {}).get("slot") == slot:
            # Until there is a promotion, keep the best non-passing candidate
            # in the opposite slot so it remains available for explicit save.
            slot = "b" if slot == "a" else "a"
        scratch = job.path(slot+".part")
        iq_guard = None
        with _vram_phase("KL"):
            source = _proposal(job, parent, schedule, start, incumbent) if discrete else parent
            if mix == MIX_RECIPE:
                job.guard_before = guard.baseline(job,parent,state["digest"])
                if discrete:
                    candidate = guard.baseline(job,source,state["code_digest"],label="IQ")
                    iq_guard = guard.decision(job.guard_before,candidate,f"IQ {start+1}/{total}")
                    job.guard_before = iq_guard["retained"]
                    if not iq_guard["accepted"]:
                        source = parent
            steps, digest = _fit(job, source, scratch, schedule, start, rate)
            if mix == MIX_RECIPE:
                state["refine_guard_scores"][digest] = steps[-1]["guard"]["retained"]
        quality, seconds = _measure(scratch, tag, reference)
        _compatible(baseline, quality)
        rank = _rank(quality)
        accepted = better(rank, _rank(incumbent)) and better(rank, _rank(baseline))
        if expanded:
            protected = _code_safe(quality, incumbent) and _code_safe(quality, baseline)
            accepted = accepted and protected
            code = quality["selection"]["by_group"]["code"]
            print(f"Refine · {tag} · selection code KL {code['kl_divergence']:.6f} · "
                  f"Top-1 {code['top1_matches']}/{code['positions']} · "
                  f"{'pass' if protected else 'hold'}", flush=True)
        history.append(dict(tag=tag, accepted=accepted, selection=rank, steps=steps,
                            validation_seconds=seconds, codes=state.get("code_stats", []),
                            code_seconds=state.get("code_seconds", 0)))
        if iq_guard is not None:
            history[-1]["iq_guard"] = iq_guard
        if "benchmark" in quality:
            history[-1].update(selection_metrics=quality["selection"]["metrics"],
                               report_metrics=quality["metrics"],
                               report_mean_hidden_nmse=_rank(quality, False)[-1],
                               selection_hash=quality["selection"]["token_ids_sha256"],
                               report_hash=quality["token_ids_sha256"])
        if expanded:
            history[-1].update(code_guard=protected, selection_code=code,
                               report_code=quality["by_group"]["code"])
        if accepted:
            parent = scratch
            state.update(slot=slot, digest=digest, refine_best=quality, refine_best_tag=tag)
        print(f"Refine · {tag} · selection KL {rank[1]:.7f} · "
              f"{'new best' if accepted else 'keep previous'}", flush=True)
        for key in ("scale_progress", "code_digest", "code_stats", "code_seconds"):
            state.pop(key, None)
        last = dict(slot=slot, digest=digest, quality=quality, tag=tag)
        if expanded and parent == original and state.get("refine_last"):
            previous = state["refine_last"]
            if _rank(previous["quality"]) <= rank:
                last = previous
        job.save(f"refine {start+HALF}/{total}", refine_history=history, refine_last=last)
        if discrete:
            # Only the job's disposable code proposal, after sealing the winner.
            with job.path("codes.part").open("wb"):
                pass

    progress(phase="Verify", done=0, total=1)
    best = state["refine_best"]
    # Selection uses development scores exclusively. The report split may veto
    # publication once; it never picks a checkpoint or drives the optimizer.
    passed = parent != original and better(_rank(best, False), _rank(baseline, False))
    if expanded:
        passed = passed and _code_safe(best, baseline, selection=False)
    selected = state.get("refine_best_tag", "baseline")
    if parent == original:
        # Offer the best evaluated proposal (the last proposal for legacy jobs).
        last = state.get("refine_last")
        if not last:
            last = dict(slot=job.other(), tag=history[-1]["tag"])
            path = job.path(last["slot"]+".part")
            last["quality"], _ = _measure(path, last["tag"], reference)
            _compatible(baseline, last["quality"])
            with path.open("rb") as f:
                last["digest"] = job.seal(f)
        parent = job.path(last["slot"]+".part")
        best, selected = last["quality"], last["tag"]
        state.update(slot=last["slot"], digest=last["digest"])
    report = dict(recipe=recipe, previous_id=prior["id"], previous_sha256=prior["sha256"],
                  steps=len(history)*HALF, rounds=len(history)//2, stopped_early=len(history)*HALF < total,
                  ranking=["score", "kl", "kl_p95", "top1_disagreement", "mean_hidden_nmse"],
                  initial=_rank(baseline, False), final=_rank(best, False),
                  initial_selection=_rank(baseline), final_selection=_rank(best), selected=selected,
                  initial_report_metrics=baseline["metrics"], final_report_metrics=best["metrics"],
                  passed=passed, published=passed, history=history, baseline_seconds=state["baseline_seconds"],
                  cache_hits=sum(s["cache_hit"] for r in history for s in r["steps"]),
                  teacher_signature=state["scale_teacher"]["signature"],
                  calibration_sha256=schedule["sha256"], calibration_tokens=state["kl_calibration"]["tokens"],
                  tokens=sum(s["tokens"] for r in history for s in r["steps"]),
                  kl_direction="source || gguf", optimizer="Lion", teacher="merged ARA BF16")
    frozen = _frozen(job)
    report["protect_ara"] = bool(frozen)
    if frozen:
        _verify_frozen(original, parent, frozen)
        report["ara_protection"] = dict(state["ara_protection"], verified=True, count=len(frozen))
    if expanded:
        info = state["kl_calibration"]
        report.update(requested_steps=total, epochs=epochs, inputs_per_step=tokens*epochs//total,
                      unique_windows=tokens//info["tokens_per_window"], unique_train_tokens=tokens,
                      processed_train_tokens=report["tokens"], calibration_recipe=info["recipe"],
                      kl_positions=sum(s["positions"] for r in history for s in r["steps"]),
                      windows=info["windows"], languages=info["languages"], tasks=info["tasks"],
                      sources=info["sources"], iq_windows=len(schedule["iq_batches"][HALF]), last_six_lr_multiplier=.5,
                      code_weight=(info["group_tokens"]["code"]/(tokens//total) if "group_tokens" in info else .25),
                      report_code_guard=_code_safe(best, baseline, selection=False))
        if "guard" in info:
            report.update(step_guard=info["guard"],group_tokens_per_step=info["group_tokens"],
                          retained_updates=sum(s["guard"]["accepted"] for row in history for s in row["steps"]))
        if full_iq:
            report.update(iq_tokens_per_pass=report["iq_windows"]*info["tokens_per_window"],
                          iq_layer_limit=FULL_IQ_LAYERS, iq_block_fraction=1/FULL_IQ_FRACTION,
                          updates_per_step=schedule["updates_per_step"], initial_lr=initial_lr,
                          optimizer_updates=report["steps"]*schedule["updates_per_step"])
        if unique:
            report["source_sha256"] = info["source_sha256"]
        if report["tokens"] != info["tokens"] * report["epochs"]:
            raise ValueError("Incomplete refinement token coverage")
    progress(phase="Verify", done=1, total=1)
    if embedded is not None:
        # The caller owns publication. A fallback proposal must never displace
        # the sealed input when either independent validation gate fails.
        _check(parent, state["digest"])
        report.pop("published")
        report.update(embedded=True, baseline_reused=True)
        result.update(quality=best, refinement=report, sha256=state["digest"])
        return parent, result
    if not passed:
        from .quant_resume import _json
        _json(job.path("refinement.json"), report)
        print(f"Refine · 개선 기준 미충족 · {selected} 후보 별도 자동 저장 · 기존 GGUF 유지", flush=True)
    _check(parent, state["digest"])
    if resolve_model(prior["id"]) != (original, prior):
        raise ValueError("Base model changed during refinement")
    result.update(quality=best, refinement=report,
                  calibration=dict(recipe=state["kl_recipe"], sha256=schedule["sha256"]))
    # Reclaim the rejected candidate before writing the final verified copy.
    with job.path(job.other()+".part").open("wb"):
        pass
    with parent.open("rb") as handle:
        _publish_bytes(handle, tmp, prior["profile"], result)
    if result["sha256"] != state["digest"]:
        raise ValueError("Refined GGUF changed during publication")
    return result
