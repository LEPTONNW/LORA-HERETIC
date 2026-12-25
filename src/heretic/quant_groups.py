# SPDX-License-Identifier: AGPL-3.0-or-later
"""Disjoint precision budgets for Gemma's decoder. Only the loss crosses groups."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import torch

from . import quant_rco
from .quant_budget import _PROJECTIONS

PREFIX = "model.language_model."
EMBED = PREFIX + "embed_tokens.weight"
OUTPUTS = {"attn": "self_attn.o_proj", "mlp": "mlp.down_proj"}
GROUPS = ("attention", "mlp", "ara_attention", "ara_mlp")


def ara_projections(path):
    """Resolve the exported plan to (zero-based layer, local projection name)."""
    meta = json.loads(path.read_bytes())
    plan = meta["plan"]
    layers = plan["layers"]
    if (meta.get("export_kind", "merged") != "merged"
            or not isinstance(layers, list) or len(layers) != 60):
        raise ValueError("Expected a merged Gemma 4 31B ARA plan")
    edited = set()
    for i, row in enumerate(layers):
        if not isinstance(row, dict) or type(row.get("slot")) is not int or row["slot"] < -1:
            raise ValueError(f"Invalid ARA slot at layer {i}")
        if not row["slot"]:
            continue
        # The old, unstaged bank applied both projections per nonzero slot.
        mode = row.get("mode", "both" if "stage" not in plan else None)
        if mode not in ("attn", "mlp", "both"):
            raise ValueError(f"Invalid ARA mode at layer {i}")
        for tag, component in OUTPUTS.items():
            if mode in (tag, "both"):
                edited.add((i, component + ".weight"))
    return meta["trial"], edited


def bind_protection(job, folder, entries, enabled):
    """Resolve the user's choice before calibration and pin it across resumes."""
    policy = None
    if enabled:
        try:
            trial, edited = ara_projections(folder / "layerwise-ara.json")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("ARA 행렬 보호에 필요한 병합 기록을 확인할 수 없습니다.") from exc
        if type(trial) is not int or trial < 1 or not edited or any(
            f"{PREFIX}layers.{i}.{local}" not in entries for i, local in edited
        ):
            raise ValueError("ARA 보호 대상과 입력 모델이 일치하지 않습니다.")
        policy = dict(trial=trial, matrices=[list(key) for key in sorted(edited)])
    if "identity" in job.state and job.state.get("ara_protection") != policy:
        raise ValueError("ARA 행렬 보호 설정 또는 병합 대상이 체크포인트와 다릅니다.")
    if policy:
        job.state["ara_protection"] = policy
        print(f"Refine · ARA protection ON · Trial {trial} · {len(edited)} matrices", flush=True)
    else:
        print("Refine · ARA protection OFF", flush=True)


def partition(rows, folder, pair=None):
    """Identify modified *projections*, never every matrix in an edited layer."""
    names = {r["name"] for r in rows}
    if pair is not None:
        # paired_source verified the hashes and the trial before calibration.
        edited = set(pair["repacked"])
        trial, source = pair["trial"], "verified_repacked"
    else:
        edited, trial, source = set(), None, "no_ara_metadata"
        path = folder / "layerwise-ara.json"
        if path.is_file():
            trial, projections = ara_projections(path)
            source = "layerwise_plan"
            edited = {f"{PREFIX}layers.{i}.{name}" for i, name in projections}
    if not edited <= names or any(not k.endswith((".self_attn.o_proj.weight", ".mlp.down_proj.weight"))
                                  for k in edited):
        raise ValueError("ARA projection list differs from the sensitivity table")
    labels = {}
    for row in rows:
        key = row["name"]
        if key == EMBED:
            labels[key] = "embedding"
            continue
        prefix = f"{PREFIX}layers.{row['layer']}."
        part = key.removeprefix(prefix).removesuffix(".weight")
        if not key.startswith(prefix) or not key.endswith(".weight") or part not in _PROJECTIONS.values():
            raise ValueError(f"Unrecognized decoder matrix {key}")
        labels[key] = ("ara_" if key in edited else "") + (
            "attention" if part.startswith("self_attn.") else "mlp")
    if len(labels) != len(rows) or EMBED not in labels:
        raise ValueError("Expected unique matrices and one tied embedding")
    identity = dict(version=1, source=source, trial=trial, edited=sorted(edited),
                    counts=dict(Counter(labels.values())))
    return labels, identity


def verify_payload(quality, targets, labels):
    """Check actual GGUF tensor sizes, independent of allocation predictions."""
    tensors = {t["name"]: t for layer in [*quality["layers"], quality["shared"]]
               for t in layer["tensors"]}
    paths = {v: k for k, v in _PROJECTIONS.items()}
    sizes = Counter()
    for key, label in labels.items():
        if key == EMBED:
            name = "token_embd.weight"
        else:
            index, suffix = key.split(".layers.")[1].split(".", 1)
            name = f"blk.{index}.{paths[suffix.removesuffix('.weight')]}.weight"
        sizes[label] += tensors[name]["bytes"]
    if dict(sizes) != {k: v["bytes"] for k, v in targets.items()}:
        raise ValueError("GGUF group payload differs from its sensitivity budget")
    return dict(sizes)


class _Exact:
    """An attainable integer target, reduced by local floors and a local byte GCD."""
    def __init__(self, sizes, allowed, seed):
        low = np.where(allowed, sizes, np.iinfo(np.int64).max).min(1)
        high = np.where(allowed, sizes, 0).max(1)
        spent = int(sizes[np.arange(len(seed)), seed].sum())
        target = spent - int(low.sum())
        # Solve on the smaller side of the grid to bound the backtracking table.
        if int(high.sum()) - spent < target:
            target = int(high.sum()) - spent
            delta = high[:, None] - sizes
        else:
            delta = sizes - low[:, None]
        unit = int(np.gcd.reduce(delta[allowed])) or 1
        self.capacity, remainder = divmod(target, unit)
        if remainder or target < 0:
            raise ValueError("Unreachable group target")
        allowed &= delta <= target
        self.choices = [[(int(j), int(delta[i,j] // unit)) for j in np.flatnonzero(mask)]
                        for i, mask in enumerate(allowed)]

    def batch(self, scores):
        """Vectorize the draw axis only. Preserve scalar tie order and exact bytes."""
        draws, rows, _ = scores.shape
        cap = self.capacity
        prev = np.full((draws,cap+1),np.inf)
        prev[:,0] = 0.
        back = np.empty((rows,draws,cap+1),np.uint8)
        for i, choices in enumerate(self.choices):
            cur = np.full_like(prev,np.inf)
            for j, delta in choices:
                value = prev[:,:cap+1-delta] + scores[:,i,j,None]
                dest = cur[:,delta:]
                np.copyto(back[i,:,delta:],j,where=value < dest)
                np.minimum(dest,value,out=dest)
            prev = cur
        if not np.isfinite(prev[:,cap]).all():
            raise ValueError("No finite exact batched assignment")
        result = np.empty((draws,rows),np.int64)
        remaining = [cap]*draws
        for i in reversed(range(rows)):
            offsets = dict(self.choices[i])
            for j,p in enumerate(remaining):
                choice = back[i,j,p]
                result[j,i] = choice
                remaining[j] -= offsets[int(choice)]
        if any(remaining):
            raise ValueError("Incorrect RCO backtracking budget")
        return result

    def __call__(self, scores):
        cap = self.capacity
        prev = np.full(cap+1, np.inf)
        prev[0] = 0.
        back = np.empty((len(scores), cap+1), np.uint8)
        for i, choices in enumerate(self.choices):
            cur = np.full_like(prev, np.inf)
            for j, delta in choices:
                value = prev[:cap+1-delta] + scores[i, j]
                np.copyto(back[i, delta:], j, where=value < cur[delta:])
                np.minimum(cur[delta:], value, out=cur[delta:])
            prev = cur
        if not np.isfinite(prev[cap]):
            raise ValueError("No finite exact assignment for RCO group")
        result = np.empty(len(scores), np.int64)
        for i in reversed(range(len(scores))):
            result[i] = back[i, cap]
            cap -= next(d for j, d in self.choices[i] if j == result[i])
        return result


class GroupDP:
    """One joint sample and gradient, with separate exact DPs and Adam projections."""
    def __init__(self, labels, sizes, *, seed=None, allowed=None):
        sizes = np.asarray(sizes, dtype=np.int64)
        if sizes.ndim != 2 or len(labels) != len(sizes) or (sizes <= 0).any():
            raise ValueError("Invalid grouped RCO costs")
        self.sizes = sizes
        self.costs = torch.tensor(sizes, dtype=torch.float64) / 1.e7
        self.seed = np.zeros(len(labels), dtype=np.int64) if seed is None else np.array(seed)
        masks = np.ones_like(sizes, dtype=bool) if allowed is None else np.array(allowed, dtype=bool)
        if not masks[np.arange(len(labels)), self.seed].all():
            raise ValueError("Group seed violates a precision floor")
        self.parts, self.targets = [], {}
        tags = np.asarray(labels)
        for tag in dict.fromkeys(labels):
            idx = np.flatnonzero(tags == tag)
            cost, mask, start = sizes[idx], masks[idx], self.seed[idx]
            amount = int(cost[np.arange(len(idx)), start].sum())
            self.targets[tag] = amount
            solver = _Exact(cost, mask, start)
            if sizes.shape[1] == 2 and allowed is None:
                from .quant_adjacent import movable
                fixed = not movable(cost)
            else:
                fixed = (mask.sum(1) > 1).sum() < 2
            if fixed:
                mask[:] = False
                mask[np.arange(len(idx)), start] = True
            else:
                self.parts.append((idx, solver, amount/1.e7))
            masks[idx] = mask
        self.allowed = torch.from_numpy(masks)

    def batch(self, scores):
        values = scores.detach().numpy()
        result = np.tile(self.seed,(len(values),1))
        for idx, solver, _ in self.parts:
            result[:,idx] = solver.batch(values[:,idx])
        return result

    def __call__(self, scores):
        values = scores.detach().numpy()
        out = self.seed.copy()
        for idx, solver, _ in self.parts:
            out[idx] = solver(values[idx])
        return out

    def retract(self, x):
        result = torch.zeros_like(x).masked_fill(~self.allowed, -1e10)
        for idx, _, target in self.parts:
            result[idx] = quant_rco.retract(x[idx], self.costs[idx], target, self.allowed[idx])
        return result

    def update(self, logits, grad, moments, step, lr):
        result = logits.clone()
        m, v = (torch.zeros_like(logits) for _ in range(2))
        for idx, _, target in self.parts:
            old = (moments[0][idx], moments[1][idx])
            result[idx], (m[idx], v[idx]) = quant_rco.update(
                logits[idx], grad[idx], old, self.costs[idx], target, self.allowed[idx], step, lr)
        return result, (m, v)

    def report(self, labels, elements, decision):
        sizes = self.sizes[np.arange(len(decision)), decision]
        result = {}
        for tag, budget in self.targets.items():
            mask = np.asarray(labels) == tag
            if int(sizes[mask].sum()) != budget:
                raise ValueError(f"RCO budget changed for {tag}")
            count = int(elements[mask].sum())
            result[tag] = dict(bytes=budget, matrices=int(mask.sum()), elements=count,
                               bpw=8*budget/count)
        return result
