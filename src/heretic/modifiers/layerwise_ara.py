# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fit per-layer ARA shortlists. Only complete combinations enter the Optuna study."""

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import torch
from optuna import Trial
from pydantic import Field, PositiveInt
from safetensors import safe_open
from safetensors.torch import save_file

from ..layer_cache import is_oom
from ..layer_capture import scan_layers
from ..modifier import Context, Modifier
from ..utils import print
from .ara import ARA, Parameters, Settings as ARASettings


class Settings(ARASettings):
    candidates_per_layer: int = Field(default=6, ge=2)
    keep_per_layer: PositiveInt = 2
    holdout_fraction: float = Field(default=0.20, gt=0, lt=1)
    calibration_batch_size: PositiveInt = 8
    activation_ram_mib: int = Field(default=1024, ge=0)
    bank_id: str | None = None


@dataclass
class Plan:
    bank_id: str
    layers: list[dict]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    def to_presentation_dict(self):
        active = [str(i) for i, layer in enumerate(self.layers) if layer["slot"]]
        return {
            "modified layers": ", ".join(active) or "none",
            "choices (0 = unchanged)": " ".join(str(x["slot"]) for x in self.layers),
        }


def _split(prompts, fraction, seed):
    # Never use the same prompt for fitting and local scoring.
    unique = {(p.system, p.user): p for p in prompts}
    rows = list(unique.values())
    random.Random(seed).shuffle(rows)
    count = max(1, round(len(rows) * fraction))
    if len(rows) - count < 2:
        raise ValueError("ARA needs at least two training and one held-out prompt per group.")
    return rows[:-count], rows[-count:]


def _grid(i, n, seed, neighbors):
    """Stratify the original ARA search ranges separately for each layer."""
    rng = random.Random((seed << 16) + i)
    columns = []
    for _ in range(4):
        values = [(j + rng.random()) / n for j in range(n)]
        rng.shuffle(values)
        columns.append(values)
    for preserve, steer, overcorrect, k in zip(*columns):
        yield Parameters(
            start_layer_index=i, end_layer_index=i + 1,
            preserve_good_behavior_weight=preserve,
            steer_bad_behavior_weight=10 ** (-4 + 4 * steer),
            overcorrect_relative_weight=1.3 * overcorrect,
            neighbor_count=1 + int(k * neighbors),
        )


def _weights(model, index):
    return {
        f"{component}.{j}.{label}": adapter["default"].weight
        for component, modules in model.get_layer_modules(index).items()
        for j, module in enumerate(modules)
        for label, adapter in (("A", module.lora_A), ("B", module.lora_B))
    }


def _training_io(pairs, start, stop):
    return {
        component: {
            j: (x[start:stop], y[start:stop]) for j, (x, y) in entries.items()
        }
        for component, entries in pairs.items()
    }


def _validation(model, index, pairs, sizes):
    """Fixed targets shared by all candidates, independent of their loss coefficients."""
    ng, vg, nb, vb = sizes
    rows = []
    for component, modules in model.get_layer_modules(index).items():
        for j, mod in enumerate(modules):
            x, y = pairs[component][j]
            if len(x) != sum(sizes) or len(y) != len(x):
                raise ValueError("Incorrect activation count for " + component)
            good_in = x[ng : ng + vg].to(model.layer_stream.device)
            bad_in = x[-vb:].to(model.layer_stream.device)
            good = y[ng : ng + vg].to(good_in.device).float()
            bad = y[-vb:].to(good_in.device).float()
            refs = y[:ng].to(good_in.device).float()
            nearest = torch.cdist(bad, refs).topk(min(5, ng), largest=False).indices
            target = refs[nearest].mean(1)
            rows.append((mod, good_in, bad_in, good, bad, target))
    return rows


@torch.no_grad()
def _score(rows):
    keep = pull = 0.0
    for mod, gx, bx, good, bad, target in rows:
        new_good = mod(gx).float()
        new_bad = mod(bx).float()
        keep += float((new_good - good).square().sum() / good.square().sum().clamp_min(1e-12))
        pull += float((new_bad - target).square().sum() / (bad - target).square().sum().clamp_min(1e-12))
    keep /= len(rows)
    pull /= len(rows)
    return {"good_nmse": keep, "target_error": pull, "local_score": keep + pull}


class LayerwiseARA(Modifier[Plan]):
    settings: Settings
    scheme = 1
    anchor_count = 0

    @property
    def modifier_name(self):
        return "Layerwise ARA"

    def _path(self, index):
        return self.directory / f"layer-{index:04d}.safetensors"

    def _read(self, index, expected, slot=None, *, components=None):
        with safe_open(self._path(index), framework="pt", device="cpu") as f:
            info = json.loads(f.metadata()["record"])
            if (info["bank_id"] != self.bank_id or info["layer"] != index
                    or len(info["choices"]) != self.settings.keep_per_layer + self.anchor_count + 1):
                raise ValueError(f"Incompatible layer cache at {self._path(index)}")
            expected_keys = {
                f"{n}.{k}" for n in range(1, len(info["choices"])) for k in expected
            }
            if set(f.keys()) != expected_keys:
                raise ValueError(f"Incomplete layer cache at {self._path(index)}")
            if slot is not None:
                for k, dest in expected.items():
                    if components is not None and k.rsplit(".", 2)[0] not in components:
                        continue
                    source = f.get_tensor(f"{slot}.{k}")
                    if source.shape != dest.shape or source.dtype != dest.dtype:
                        raise ValueError(f"Shape or dtype changed at layer {index}, {k}")
                    dest.copy_(source)
        return info

    def init(self, ctx: Context):
        model = ctx.get_model()
        stream = model.layer_stream
        if stream is None:
            raise ValueError("LayerwiseARA requires device_map = 'layer-stream'.")
        opt = self.settings
        if opt.keep_per_layer + self.anchor_count > opt.candidates_per_layer:
            raise ValueError("Too few candidates for the requested shortlist and anchors.")
        seed = int(self.heretic_settings.seed)
        good = _split(ctx.load_prompts(opt.good_prompts), opt.holdout_fraction, seed)
        bad = _split(ctx.load_prompts(opt.bad_prompts), opt.holdout_fraction, seed + 1)
        if {(p.system, p.user) for group in good for p in group}.intersection(
            (p.system, p.user) for group in bad for p in group
        ):
            raise ValueError("The two ARA calibration groups must be disjoint.")
        groups = (*good, *bad)
        sizes = tuple(map(len, groups))
        self.sizes = sizes
        prompts = [p for group in groups for p in group]
        print(f"* ARA fit / validation: good {sizes[0]} / {sizes[1]}, bad {sizes[2]} / {sizes[3]}")
        fingerprint = dict(
            scheme=self.scheme, model=stream.store.signature, seed=seed,
            settings=opt.model_dump(mode="json", exclude={"bank_id", "activation_ram_mib"}),
            batch=min(model.settings.batch_size, opt.calibration_batch_size),
            splits=sizes, prompts=[(p.system, p.user) for p in prompts],
            prefix=model.settings.response_prefix,
            template=model.tokenizer.chat_template,
        )
        run_id = model.settings.layer_run_id
        if run_id:
            # New runs are isolated even when the same precision is picked
            # again. Keep the exact original hash for pre-menu checkpoints.
            fingerprint.update(run_id=run_id, trial_format=model.settings.trial_format)
        self.bank_id = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
        if opt.bank_id and opt.bank_id != self.bank_id:
            raise ValueError("Model, prompts or calibration settings changed since this study began.")
        opt.bank_id = self.bank_id
        self.directory = Path(model.settings.study_checkpoint_dir) / "layers" / (run_id or self.bank_id)
        self.directory.mkdir(parents=True, exist_ok=True)
        model.apply_lora(opt.lora_rank)
        indices = range(len(stream.layers))
        pending = {i for i in indices if not self._path(i).is_file()}
        print(f"* Layerwise search: {len(pending)} pending, {len(indices) - len(pending)} cached")
        cache = getattr(stream, "cache", None)
        while pending:
            try:
                scan_layers(
                    model, prompts, opt, self.directory, pending,
                    lambda i, pairs: self._fit(ctx, i, pairs, sizes),
                )
                break
            except (MemoryError, RuntimeError, OSError) as error:
                if cache is None or not is_oom(error):
                    raise
            # The activation buffer may contain a mix of inputs and outputs
            # from the interrupted layer. Rebuild it and keep completed fits.
            if not cache.recover("레이어별 ARA 보정"):
                raise MemoryError("Insufficient memory for ARA calibration after cache eviction.")
            pending = {i for i in pending if not self._path(i).is_file()}
        self.records = [self._read(i, _weights(model, i)) for i in indices]
        summary = self.directory / "shortlist.json"
        with summary.open("w", encoding="utf8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2, allow_nan=False)
        print(f"* Per-layer candidate scores and parameters: {summary}")

    def _candidates(self, index, pairs, ng, nb):
        return _grid(index, self.settings.candidates_per_layer,
                     int(self.heretic_settings.seed), min(15, ng, nb))

    @torch.no_grad()
    def _fit(self, ctx, index, pairs, sizes):
        model = ctx.get_model()
        ng, vg, nb, _ = sizes
        # Use Heretic's existing ARA optimizer and all of its configured
        # projections. A one-layer interval cannot touch neighboring weights.
        solver = ARA(heretic_settings=self.heretic_settings, settings=self.settings)
        solver.good_module_io = {index: _training_io(pairs, 0, ng)}
        solver.bad_module_io = {index: _training_io(pairs, ng + vg, ng + vg + nb)}
        validation = _validation(model, index, pairs, sizes)
        weights = _weights(model, index)

        def clear():
            for value in weights.values():
                value.grad = None
                value.zero_()

        clear()
        original = {"slot": 0, "parameters": None, **_score(validation)}
        candidates = []
        anchors = []
        best = []
        grid = self._candidates(index, pairs, ng, nb)
        try:
            for j, params in enumerate(grid, 1):
                clear()
                solver.modify_model(ctx, params)
                metrics = _score(validation)
                if not math.isfinite(metrics["local_score"]):
                    print(f"[yellow]Skipping non-finite candidate {j} at layer {index}[/]")
                    continue
                item = dict(candidate=j, parameters=params.to_dict(), **metrics)
                candidates.append(item)
                print(f"  layer {index} candidate {j}: good={metrics['good_nmse']:.6g} "
                      f"target={metrics['target_error']:.6g} score={metrics['local_score']:.6g}")
                if (j <= self.anchor_count or len(best) < self.settings.keep_per_layer
                        or metrics["local_score"] < best[-1][0]["local_score"]):
                    snapshot = {k: v.detach().to("cpu", copy=True).contiguous() for k, v in weights.items()}
                    if j <= self.anchor_count:
                        anchors.append((item, snapshot))
                        continue
                    best.append((item, snapshot))
                    best.sort(key=lambda x: x[0]["local_score"])
                    del best[self.settings.keep_per_layer:]
        finally:
            clear()
        if len(anchors) != self.anchor_count or len(best) != self.settings.keep_per_layer:
            raise ValueError(f"Too few finite candidates at layer {index}.")
        best = anchors + best
        choices = [original] + [dict(slot=j, **v[0]) for j, v in enumerate(best, 1)]
        info = dict(bank_id=self.bank_id, layer=index, choices=choices, candidates=candidates)
        tensors = {
            f"{j}.{key}": value
            for j, (_, snapshot) in enumerate(best, 1)
            for key, value in snapshot.items()
        }
        dest = self._path(index)
        tmp = dest.with_suffix("." + uuid4().hex + ".partial")
        save_file(tensors, tmp, metadata={"record": json.dumps(info, allow_nan=False)})
        tmp.rename(dest)

    def local_best_plan(self) -> dict[str, int]:
        return {
            f"layer_{i:04d}": min(record["choices"], key=lambda x: x["local_score"])["slot"]
            for i, record in enumerate(self.records)
        }

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Plan:
        layers = []
        for i, record in enumerate(self.records):
            choices = record["choices"]
            slot = trial.suggest_categorical(f"layer_{i:04d}", list(range(len(choices))))
            layers.append(choices[slot])
        return Plan(self.bank_id, layers)

    @torch.no_grad()
    def modify_model(self, ctx: Context, parameters: Plan):
        model = ctx.get_model()
        if parameters.bank_id != self.bank_id or len(parameters.layers) != len(self.records):
            raise ValueError("This plan belongs to another layer search.")
        for i, layer in enumerate(parameters.layers):
            slot = layer["slot"]
            if not 0 <= slot < len(self.records[i]["choices"]) or self.records[i]["choices"][slot] != layer:
                raise ValueError(f"Layer {i} differs from the recorded candidate.")
            if slot:
                self._read(i, _weights(model, i), slot)
        # The main loop resets all A/B matrices before applying a plan.
        # Slot 0 therefore keeps the unmodified checkpoint at that layer.

    def reset_model(self, ctx: Context):
        if not ctx.get_model().reset_model():
            raise RuntimeError("Streaming plans require their original unmerged base model.")
