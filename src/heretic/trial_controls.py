# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in study controls and merged BF16 checks, separate from the objectives."""
from contextlib import contextmanager
from dataclasses import replace
from os.path import commonprefix
from pathlib import Path
import math
import shutil
from tempfile import TemporaryDirectory
from time import monotonic
from fnmatch import fnmatchcase


def select_modules(layer, patterns, width):
    """Resolve output modules by relative path. PEFT wrappers are leaves."""
    import torch
    from peft.tuners.tuners_utils import BaseTunerLayer

    seen, selected = {}, {}
    def visit(parent, prefix=""):
        for name, child in parent.named_children():
            key = prefix + name
            yield key, child
            if not isinstance(child, BaseTunerLayer):
                yield from visit(child, key + ".")

    candidates = list(visit(layer))
    for component, names in patterns.items():
        if not names or not all(x.strip() for x in names):
            raise ValueError("Empty layer_module_targets pattern")
        for path, module in candidates:
            if not any(fnmatchcase(path, expr) for expr in names):
                continue
            if not hasattr(module, "weight") and isinstance(getattr(module, "linear", None), torch.nn.Module):
                module = module.linear
            base = getattr(module, "base_layer", module)
            weight = getattr(base, "weight", None)
            if (not isinstance(weight, torch.Tensor) or weight.ndim != 2
                    or getattr(base, "out_features", None) != width):
                raise ValueError(f"{path}: expected 2D projection with output width {width}")
            if id(module) in seen:
                if seen[id(module)] != component:
                    raise ValueError(f"Duplicate component mapping for {path}")
                continue
            seen[id(module)] = component
            selected.setdefault(component, []).append(module)
    if not selected:
        raise ValueError("No layer_module_targets matched this layer")
    return selected


def whitespace_extension(responses):
    # The template already closed thinking. Never turn shared answer text
    # (including another opening tag) into the next run's assistant prefix.
    prefix = commonprefix(responses).rstrip(" ")
    return prefix if prefix.isspace() else ""


class StopLimits:
    def __init__(self, limits, seconds):
        self.limits = dict(limits)
        for name, cap in self.limits.items():
            if (name not in ("Refusals", "KL divergence") or not math.isfinite(cap)
                    or cap < 0 or (name == "Refusals" and cap > 1)):
                raise ValueError(f"Invalid trial_stop_max_scores entry: {name}")
        self.deadline = monotonic() + seconds if seconds is not None else None
        self.reason = None

    def after(self, study, trial):
        from optuna.trial import TrialState
        if trial.state != TrialState.COMPLETE:
            return
        scores = {s["name"]: s["score"]["value"] for s in trial.user_attrs["scores"]}
        if self.limits and all(scores[k] <= v for k, v in self.limits.items()):
            self.reason = "score_limits"
        elif self.deadline is not None and monotonic() >= self.deadline:
            self.reason = "time_limit"
        if self.reason:
            study.set_user_attr("optimization_stopped", self.reason)
            study.stop()


@contextmanager
def merged_weights(model, scratch):
    """Use the exporter's exact BF16 rounding, materializing only changed matrices."""
    import torch
    from .layer_stream import Checkpoint
    from .disk_guard import check, FLOOR

    stream = model.layer_stream
    entries = {k: v for k, v in stream.store.entries.items()
               if k.startswith("model.language_model.") or (stream.qwen4 and k == "lm_head.weight")}
    edits = {k: mod for k, mod in stream.projections.items()
             if torch.count_nonzero(mod.lora_B["default"].weight).item()}
    required = sum(entries[k].length for k in edits)
    if shutil.disk_usage(scratch).free < required + FLOOR:
        raise OSError("Insufficient scratch space for merged BF16 review")
    with TemporaryDirectory(dir=scratch, prefix=".merged-review-") as temp:
        path = Path(temp) / "matrices.bin"
        with path.open("xb") as out:
            for key, mod in edits.items():
                check(scratch)
                entry = entries[key]
                start = out.tell()
                Checkpoint._write_tensor(out, entry, mod, False)
                if out.tell() - start != entry.length:
                    raise IOError(f"Incomplete merged matrix: {key}")
                entries[key] = replace(entry, file=path, offset=start)
        stream._kl_prefix = None
        stream.cache.clear()
        stream.cache.uses.clear()
        try:
            with stream.text_weights(entries), model.model.disable_adapter():
                stream.populate_cache()
                yield
        finally:
            stream._kl_prefix = None
            stream.cache.clear()
            stream.cache.uses.clear()


def review_top(study, trials, count, limit, model, evaluator, modifier, settings):
    from .plugin import Context
    from .trial_review import review
    from .utils import print
    from .tui_bridge import send

    scorer = evaluator.refusal_scorer()
    if scorer is None:
        raise ValueError("Merged review needs the layerwise audit scorer.")
    ranked = sorted(trials, key=lambda t: (t.values[1] > limit, *t.values, t.number))[:count]
    ctx = Context(settings=settings, model=model)
    for trial in ranked:
        number = trial.user_attrs["index"]
        key = f"audit_merged_{number}"
        if study.user_attrs.get(key):
            continue
        send("phase", text=f"BF16 병합 재평가 · #{number}")
        try:
            modifier.reset_model(ctx)
            modifier.modify_model(ctx, modifier.parameters_class.from_dict(trial.user_attrs["parameters"]))
            with merged_weights(model, settings.study_checkpoint_dir):
                record = review(scorer, model, trial, merged=True)
                kl = evaluator.layerwise_kl().get_score(Context(settings=settings, model=model)).value
                if not math.isfinite(kl):
                    raise ValueError("Non-finite merged KL")
                record["merged_kl"] = kl
                study.set_user_attr(key, record)
                print(f"* BF16 merged #{number} · KL {kl:.6f}")
        finally:
            modifier.reset_model(ctx)
