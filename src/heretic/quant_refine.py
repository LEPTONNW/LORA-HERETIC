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
from .quant_block import NAMES
from .quant_calibration import kl_schedule
from .quant_codes import SPECS, expand, repack
from .quant_guard import metrics_vector, score_vector
from .quant_kl import ModelKL, STEPS
from .quant_report import _Weights, quality_report
from .quant_sampling import GIB, host_room
from .quant_resume import progress
from .quant_scale import LR, _apply, _packed, _train
from .quant_selection import _publish_bytes, comparable
from .quant_teacher import TeacherCache

RECIPE = "refine-iq-v1"
ROUND = 8
HALF = ROUND // 2
PATIENCE = 2
LAYERS = 6
FRACTION = 16
# Keep the existing precision and sign bits even for mixed IQ/K layouts.
VECTOR_KINDS = {kind for kind, (_, width) in SPECS.items() if width > 1}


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


def _targets(quality):
    # Prefer places where the residual error increases, not just the deepest layers.
    errors = [layer["selection_hidden_state_nmse"] for layer in quality["layers"]]
    return sorted(range(len(errors)), key=lambda i: (
        errors[i] - (errors[i-1] if i else 0.), errors[i]), reverse=True)[:LAYERS]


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
def _adjust(block, reference, power):
    """Decode neighbors only for the worst 1/16 of blocks in bounded row tiles."""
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
        indices = scores.topk(max(1, scores.numel()//FRACTION)).indices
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
def _codes(model, path, output, indices, targets):
    """Collect channel power from training windows only. Write a private proposal."""
    import dense31 as d

    powers = {}
    def observe(i, layer):
        if i not in targets:
            return
        def capture(name):
            def before(module, args):
                x = args[0].detach().reshape(-1, args[0].shape[-1])
                powers[name] = x.float().square_().mean(0)
            return before
        for name in NAMES.values():
            if name in d.paths(i):
                layer.get_submodule(name.removesuffix(".weight")).register_forward_pre_hook(capture(name))

    model.projection_observer = observe
    inputs = [torch.as_tensor(a[indices], device=model.device, dtype=torch.long) for a in model.training]
    model.prepare_inputs(*inputs)
    x = model.x
    matrices = {}
    for i, name, block in _packed(model.reader):
        if i in targets and block.kind.name in VECTOR_KINDS:
            matrices.setdefault(i, []).append((name, block))
    details = []
    print(f"Refine · IQ · layers {sorted(matrices)}", flush=True)
    with path.open("rb") as source, output.open("w+b") as dest:
        while chunk := source.read(16 << 20):
            disk_guard.check()
            dest.write(chunk)
        for i in range(max(matrices, default=-1)+1):
            powers.clear()
            x = model.layer(i, x)
            for name, block in matrices.get(i, ()):
                key = d.paths(i)[name]
                tensor = model.reader.tensors[model.reader.names[key]]
                if name not in powers:
                    raise ValueError(f"Missing input statistics: {key}")
                teacher = (model.reader.mapped(key) if isinstance(model.reader, _PagedWeights)
                           else d.read(key, "cpu"))
                dest.seek(int(tensor.data_offset))
                for start, data, changed, examined in _adjust(block, teacher, powers[name]):
                    dest.write(memoryview(data).cast("B"))
                del teacher
                details.append(dict(layer=i, matrix=name, changed=changed, examined=examined))
            if i in matrices:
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
        return _PagedEmbedding(self, key, teacher)


def _model(path, job, schedule):
    reader_type = _PagedWeights if host_room() < 10*GIB else _Weights
    if reader_type is _PagedWeights:
        print("Refine · SSD · embedding rows", flush=True)
    reader = reader_type(path, torch.device("cpu"))
    return ModelKL(reader, {}, job.kl_data, schedule["position_stride"],
                   schedule.get("chat_positions"), defer_teacher=True, adaptive=True)


def _proposal(job, parent, schedule, start, quality):
    path = job.path("codes.part")
    if job.state.get("code_digest"):
        _check(path, job.state["code_digest"])
    else:
        before = time.monotonic()
        indices = schedule["batches"][start]
        # One plain and one chat window from this step, outside both evaluation sets.
        model = _model(parent, job, schedule)
        details = _codes(model, parent, path, [indices[0], indices[-1]], _targets(quality))
        del model
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        job.save(code_digest=digest, code_stats=details, code_seconds=time.monotonic()-before)
    return path


def _fit(job, path, scratch, schedule, start, rate):
    from .project_paths import ROOT
    model = _model(path, job, schedule)
    model.spill_file = job.path("residuals.bin")
    cache = TeacherCache(job, schedule, model.cfg.vocab_size)
    cache.reuse_across_jobs(ROOT / "cache" / "quant-refine")
    shapes = [(i, name, b.data.shape[:2]) for i, name, b in _packed(model.reader)]
    if len(shapes) != 410 or len({i for i, _, _ in shapes}) != 60:
        raise ValueError("Expected 60 Gemma 4 layers and 410 decoder projections")
    params, history = _train(model, cache, job, schedule, shapes, segment=(start, HALF, rate))
    with path.open("rb") as source, scratch.open("w+b") as target:
        _apply(source, target, model.reader, params)
        checksum = job.seal(target)
    return history, checksum


def _measure(path, tag, reference):
    begin = time.monotonic()
    with _vram_phase(tag):
        quality = quality_report(path, label=tag, reference=reference)
    rank = _rank(quality)
    print(f"Refine · {tag} · KL {rank[1]:.6f} · P95 {rank[2]:.6f} · "
          f"Top-1 {100*(1-rank[3]):.3f}% · NMSE {rank[4]:.6g}", flush=True)
    return quality, round(time.monotonic()-begin, 3)


def _compatible(base, quality):
    if (not comparable(base, quality)
            or base["selection"]["token_ids_sha256"] != quality["selection"]["token_ids_sha256"]
            or base["selection"]["metrics"]["positions"] != quality["selection"]["metrics"]["positions"]):
        raise ValueError("Refinement validation set changed")


def _policy(records):
    """Lower LR on a plateau. Only complete scale + code rounds consume patience."""
    rounds = [any(r["accepted"] for r in records[i:i+2]) for i in range(0, len(records)-1, 2)]
    plateau = len(rounds) >= PATIENCE and not any(rounds[-PATIENCE:])
    rate = LR * .75**len(rounds) * .5**rounds.count(False)
    return plateau, rate * (.5 if len(records)%2 else 1.)


def refine(job, prior, tmp):
    """Resume from an immutable incumbent. Scratch is reusable only after the next commit."""
    import export31
    from .quantization import resolve_model

    state = job.state
    original, record = resolve_model(prior["id"])
    if record != prior or state.get("refine_recipe", RECIPE) != RECIPE:
        raise ValueError("Refinement input or recipe changed")
    _check(original, prior["sha256"])
    # The parent may predate the current allocation policy. Check its actual layout.
    result = export31.inspect(original, prior["profile"], target_bpw=prior["target_bpw"],
                              existing_plan=prior["plan"])
    if result["plan"] != prior["plan"] or not math.isclose(result["actual_bpw"], prior["actual_bpw"]):
        raise ValueError("Recorded GGUF layout or BPW differs from source")
    schedule = kl_schedule(state["kl_calibration"], STEPS)
    reference = {} if host_room() >= 10*GIB else None
    if "refine_initial" not in state:
        print("Refine · ARA BF16 · baseline", flush=True)
        base, elapsed = _measure(original, "baseline", reference)
        job.save("refine 0/32", refine_recipe=RECIPE, refine_initial=base, refine_best=base,
                 baseline_seconds=elapsed, digest=prior["sha256"], refine_history=[])
    baseline = state["refine_initial"]
    history = list(state["refine_history"])
    parent = job.path(state["slot"]+".part") if state["slot"] else original
    if parent != original:
        _check(parent, state["digest"])
    progress(phase="Prep", done=1, total=1)
    while len(history)*HALF < STEPS:
        plateau, rate = _policy(history)
        if plateau:
            break
        start = len(history)*HALF
        round_id = start//ROUND+1
        discrete = start % ROUND != 0
        tag = f"round-{round_id}-" + ("iq-scale" if discrete else "scale")
        incumbent = state["refine_best"]
        print(f"Refine · {tag} · LR {rate:.7f}", flush=True)
        slot = job.other()
        scratch = job.path(slot+".part")
        with _vram_phase("KL"):
            source = _proposal(job, parent, schedule, start, incumbent) if discrete else parent
            steps, digest = _fit(job, source, scratch, schedule, start, rate)
        quality, seconds = _measure(scratch, tag, reference)
        _compatible(baseline, quality)
        rank = _rank(quality)
        accepted = better(rank, _rank(incumbent)) and better(rank, _rank(baseline))
        history.append(dict(tag=tag, accepted=accepted, selection=rank, steps=steps,
                            validation_seconds=seconds, codes=state.get("code_stats", []),
                            code_seconds=state.get("code_seconds", 0)))
        if "benchmark" in quality:
            history[-1].update(selection_metrics=quality["selection"]["metrics"],
                               report_metrics=quality["metrics"],
                               selection_hash=quality["selection"]["token_ids_sha256"],
                               report_hash=quality["token_ids_sha256"])
        if accepted:
            parent = scratch
            state.update(slot=slot, digest=digest, refine_best=quality, refine_best_tag=tag)
        print(f"Refine · {tag} · {'new best' if accepted else 'keep previous'}", flush=True)
        for key in ("scale_progress", "code_digest", "code_stats", "code_seconds"):
            state.pop(key, None)
        job.save(f"refine {start+HALF}/{STEPS}", refine_history=history,
                 refine_last=dict(slot=slot, digest=digest, quality=quality, tag=tag))
        if discrete:
            # Only the job's disposable code proposal, after sealing the winner.
            with job.path("codes.part").open("wb"):
                pass

    progress(phase="Verify", done=0, total=1)
    best = state["refine_best"]
    # Selection uses development scores exclusively. The report split may veto
    # publication once; it never picks a checkpoint or drives the optimizer.
    passed = parent != original and better(_rank(best, False), _rank(baseline, False))
    selected = state.get("refine_best_tag", "baseline")
    if parent == original:
        # No promotion. Offer the last fully evaluated proposal, never a
        # renamed copy of the user's original or an unverified scratch file.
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
    report = dict(recipe=RECIPE, previous_id=prior["id"], previous_sha256=prior["sha256"],
                  steps=len(history)*HALF, rounds=len(history)//2, stopped_early=_policy(history)[0],
                  ranking=["score", "kl", "kl_p95", "top1_disagreement", "mean_hidden_nmse"],
                  initial=_rank(baseline, False), final=_rank(best, False),
                  initial_selection=_rank(baseline), selected=selected,
                  passed=passed, published=passed, history=history, baseline_seconds=state["baseline_seconds"],
                  cache_hits=sum(s["cache_hit"] for r in history for s in r["steps"]),
                  teacher_signature=state["scale_teacher"]["signature"],
                  calibration_sha256=schedule["sha256"], calibration_tokens=state["kl_calibration"]["tokens"],
                  tokens=sum(s["tokens"] for r in history for s in r["steps"]),
                  kl_direction="source || gguf", optimizer="Lion", teacher="merged ARA BF16")
    progress(phase="Verify", done=1, total=1)
    if not passed:
        from .quant_resume import _json
        _json(job.path("refinement.json"), report)
        print("Refine · 개선 기준 미충족 · 저장 여부 확인 필요", flush=True)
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
