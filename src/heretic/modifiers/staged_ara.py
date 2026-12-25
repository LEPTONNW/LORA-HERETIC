# SPDX-License-Identifier: AGPL-3.0-or-later
"""Four-stage ARA search with immutable, replayable per-layer adapters."""

import hashlib
import json
from uuid import uuid4

import torch
from pydantic import Field
from safetensors import safe_open
from safetensors.torch import save_file

from ..layer_cache import is_oom
from ..system import empty_cache
from ..tui_bridge import send
from ..utils import print
from .ara import ARA, Parameters
from .layerwise_ara import LayerwiseARA, Settings as LayerSettings, _grid, _weights
from .staged_search import COMPONENTS, PHASES, StagedPlan, propose


class Settings(LayerSettings):
    max_neighbors: int = Field(default=64, ge=1, le=64)
    kl_limit: float = Field(default=0.1, ge=0, allow_inf_nan=False)


def _publish(path, tensors, key):
    tmp = path.with_suffix("." + uuid4().hex + ".partial")
    save_file(tensors, tmp, metadata={"key": key})
    tmp.rename(path)


def _verify(file, key):
    if (file.metadata() or {}).get("key") != key:
        raise ValueError("Checkpoint belongs to another calibration or ARA proposal.")


def _targets(model, index, mode):
    return {k: v for k, v in _weights(model, index).items()
            if k.rsplit(".", 2)[0] in COMPONENTS[mode]}


def _fit_key(bank, index, row):
    payload = [bank, index, row["mode"], row["parameters"]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


class StagedARA(LayerwiseARA):
    settings: Settings
    scheme = 2
    anchor_count = 2

    @property
    def modifier_name(self):
        return "Staged ARA"

    @property
    def parameters_class(self):
        return StagedPlan

    def init(self, ctx):
        stream = ctx.get_model().layer_stream
        expected = 40 if getattr(stream, "qwen4", False) else 60
        if stream is None or len(stream.layers) != expected:
            raise ValueError("StagedARA requires Gemma 4 Dense (60 layers) or Qwen4 MoE (40 layers).")
        print("* 4단계 ARA  ·  구간 20 → 투영 비교 20 → 재최적화 30 → 층별 조정 30")
        super().init(ctx)
        self.neighbors = min(self.settings.max_neighbors, self.sizes[0], self.sizes[2])
        for i in range(len(self.records)):
            with safe_open(self._samples(i), framework="pt", device="cpu") as f:
                _verify(f, f"{self.bank_id}:{i}")
        print(f"* ARA 이웃 수 1~{self.neighbors}  ·  우선 후보 KL ≤ {self.settings.kl_limit:g}")

    def _samples(self, i):
        return self.directory / f"samples-{i:04d}.safetensors"

    def _candidates(self, index, pairs, ng, nb):
        # Only the fit split is available to the later adaptive optimizer.
        # Keep the original BF16 last-token I/O on disk, one layer per file.
        path = self._samples(index)
        key = f"{self.bank_id}:{index}"
        if not path.exists():
            start = ng + self.sizes[1]
            tensors = {
                f"{component}.{j}.{kind}": torch.cat((x[:ng], x[start:start + nb])).contiguous()
                for component, modules in pairs.items()
                for j, xy in modules.items()
                for kind, x in zip(("x", "y"), xy, strict=True)
            }
            _publish(path, tensors, key)
            del tensors
        else:
            with safe_open(path, framework="pt", device="cpu") as f:
                _verify(f, key)
        k = min(self.settings.max_neighbors, ng, nb)
        yield Parameters(index, index + 1, 0.7360, 0.0007, 1.0475, min(k, 48))
        yield Parameters(index, index + 1, 0.5437, 0.0005, 0.9949, min(k, 15))
        yield from _grid(index, self.settings.candidates_per_layer - self.anchor_count,
                         int(self.heretic_settings.seed), k)

    @torch.no_grad()
    def _fit_one(self, ctx, index, row, dest):
        model = ctx.get_model()
        stream = model.layer_stream
        ng, _, nb, _ = self.sizes
        components = COMPONENTS[row["mode"]]
        stream.cache.check_host_pressure()
        with safe_open(self._samples(index), framework="pt", device="cpu") as f:
            _verify(f, f"{self.bank_id}:{index}")
            good, bad = {}, {}
            for component in components:
                x, y = (f.get_tensor(f"{component}.0.{kind}") for kind in ("x", "y"))
                if len(x) != ng + nb or len(y) != ng + nb:
                    raise ValueError("Incomplete ARA fit samples.")
                good[component] = {0: (x[:ng], y[:ng])}
                bad[component] = {0: (x[ng:], y[ng:])}
            solver = ARA(heretic_settings=self.heretic_settings, settings=self.settings)
            solver.good_module_io = {index: good}
            solver.bad_module_io = {index: bad}
            with stream.layers[index].active():
                targets = _targets(model, index, row["mode"])
                for weight in targets.values():
                    weight.zero_()
                solver.modify_model(ctx, Parameters(**row["parameters"]), components=components)
                if not targets or not all(torch.isfinite(w).all() for w in targets.values()):
                    raise ValueError(f"Invalid ARA weights at layer {index}.")
                # The layer lease restores the CPU adapters when released.
                snapshot = {k: v.detach().cpu().contiguous() for k, v in targets.items()}
        _publish(dest, snapshot, row["fit"])

    def _refit(self, ctx, plan):
        stream = ctx.get_model().layer_stream
        pending = [(i, row) for i, row in enumerate(plan.layers) if row["slot"] == -1]
        for n, (i, row) in enumerate(pending, 1):
            row["fit"] = _fit_key(self.bank_id, i, row)
            dest = self.directory / f"fit-{row['fit']}.safetensors"
            if dest.is_file():
                continue
            send("phase", text=f"ARA 재최적화   {n}/{len(pending)}   ·   {i}층 {row['mode']}")
            engine = stream.trial_engine
            retried = False
            while True:
                try:
                    self._fit_one(ctx, i, row, dest)
                    break
                except (MemoryError, RuntimeError, OSError) as error:
                    if not is_oom(error) or (retried and (engine is not None or stream.cache.safe_mode)):
                        raise
                # Release the failed layer's traceback before recovering. A
                # quantized session still closes and reloads only once.
                if engine is not None:
                    engine.lifetime.close()
                stream.cache.recover("ARA 재최적화")
                retried = True
            if retried and engine is not None:
                empty_cache()
                engine.load()
        empty_cache()

    def suggest_parameters(self, ctx, trial):
        plan = propose(trial, self.bank_id, self.records, self.settings.kl_limit,
                       self.neighbors, int(self.heretic_settings.seed))
        trial.set_user_attr("stage", plan.stage)
        text = f"{plan.stage}/4  {PHASES[plan.stage]}"
        print(f"* [bold cyan]{text}[/]")
        send("phase", text=text)
        if plan.stage == 3:
            self.reset_model(ctx)
            self._refit(ctx, plan)
        return plan

    @torch.no_grad()
    def modify_model(self, ctx, parameters):
        # Replay only. A selected trial never reruns L-BFGS on export.
        model = ctx.get_model()
        if parameters.bank_id != self.bank_id or len(parameters.layers) != len(self.records):
            raise ValueError("Staged plan belongs to another calibration.")
        for i, row in enumerate(parameters.layers):
            slot = row["slot"]
            if not slot:
                continue
            mode = row["mode"]
            if slot > 0:
                choice = self.records[i]["choices"][slot]
                if row["parameters"] != choice["parameters"]:
                    raise ValueError(f"Staged candidate changed at layer {i}.")
                self._read(i, _weights(model, i), slot, components=COMPONENTS[mode])
                continue
            key = _fit_key(self.bank_id, i, row)
            if slot != -1 or row["fit"] != key:
                raise ValueError(f"Invalid refit record for layer {i}.")
            targets = _targets(model, i, mode)
            path = self.directory / f"fit-{key}.safetensors"
            with safe_open(path, framework="pt", device="cpu") as f:
                _verify(f, key)
                if set(f.keys()) != set(targets):
                    raise ValueError(f"Missing refit weights at layer {i}.")
                for name, dest in targets.items():
                    src = f.get_tensor(name)
                    if src.dtype != dest.dtype or src.shape != dest.shape:
                        raise ValueError(f"Incompatible refit at layer {i}, {name}.")
                    dest.copy_(src)
