# SPDX-License-Identifier: AGPL-3.0-or-later
"""Search plans for streamed models. A step is one completed full-model evaluation."""

import math
import random
from dataclasses import asdict, dataclass

from optuna.trial import TrialState

PHASES = ("", "구간 탐색", "Attention · MLP 비교", "ARA 재최적화", "층별 미세조정")
COMPONENTS = {
    "attn": ("attn.o_proj",),
    "mlp": ("mlp.down_proj",),
    "both": ("attn.o_proj", "mlp.down_proj"),
}
# Zero-based, half-open. The first two proposals check the published
# hyperparameters on our own calibration data and model, without importing weights.
INTERVALS = (
    (34, 55, 1), (30, 48, 2), (30, 48, 1), (34, 55, 2),
    (21, 56, 1), (26, 50, 1), (30, 55, 1), (34, 48, 1),
    (38, 55, 1), (42, 58, 1), (32, 52, 1), (30, 60, 1),
    (24, 44, 1), (16, 40, 1), (10, 34, 1), (0, 30, 1),
    (36, 60, 1), (28, 46, 1), (32, 58, 1), (40, 50, 1),
)


@dataclass
class StagedPlan:
    bank_id: str
    stage: int
    layers: list[dict]
    parent: int | None = None

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    def to_presentation_dict(self):
        result = {"단계": f"{self.stage}/4  {PHASES[self.stage]}"}
        if self.parent is not None:
            result["기준 Trial"] = str(self.parent)
        for mode in COMPONENTS:
            indices = [i for i, row in enumerate(self.layers) if row.get("mode") == mode]
            if indices:
                result[mode] = ", ".join(map(str, indices))
        if self.stage == 3:
            row = next(x for x in self.layers if x["slot"])
            result.update({k: f"{v:.6g}" for k, v in row["parameters"].items()
                           if not k.endswith("_layer_index")})
        return result


def completed(study):
    return study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))


def best_under_limit(trials, limit):
    return min((t for t in trials if t.values[1] <= limit),
               key=lambda t: (*t.values, t.number), default=None)


def _ranked(trials, limit):
    # Preserve an unconstrained candidate as well as low-divergence candidates.
    def key(t):
        refusal, kl = t.values
        return (kl > limit, refusal + max(0.0, kl - limit), kl, t.number)

    pool = sorted(trials, key=key)
    lowest = min(pool, key=lambda t: (*t.values, t.number))
    if pool[0].number != lowest.number:
        pool.remove(lowest)
        pool.insert(1, lowest)
    return pool


def _choice(record, slot, mode):
    if not slot:
        return {"slot": 0}
    return {"slot": slot, "mode": mode, "parameters": record["choices"][slot]["parameters"]}


def _signature(layers):
    return tuple((x["slot"], x.get("mode"), x.get("fit")) for x in layers)


def _plan(t):
    return t.user_attrs["parameters"]


def _profiles(trials, limit):
    # Compare the same ten intervals under all three masks. Attention was
    # evaluated in stage 1, so each interval needs exactly two new trials.
    seen = set()
    for t in _ranked(trials[:20], limit):
        interval = tuple(i for i, x in enumerate(_plan(t)["layers"]) if x["slot"])
        if interval not in seen:
            seen.add(interval)
            yield t


def _refit(trial, history, limit, neighbors, step):
    # Only choose parents with one component mask and shared hyperparameters.
    # Keep the incumbent in play, while revisiting other intervals and masks.
    eligible = [t for t in history if _plan(t)["stage"] != 4]
    parents = []
    seen = set()
    for t in _ranked(eligible, limit):
        key = tuple(x.get("mode") for x in _plan(t)["layers"])
        if key not in seen:
            seen.add(key)
            parents.append(t)
            if len(parents) == 4:
                break
    rank = (0, 1, 0, 2, 0, 3)[step % 6]
    parent = parents[rank % len(parents)]
    rows = _plan(parent)["layers"]
    center = next(x["parameters"] for x in rows if x["slot"])
    # Stable relative coordinates let Optuna share observations across centers.
    # Sample in log space for the steering coefficient.
    scale = 1.0 if step % 5 == 4 else (0.5 if step < 15 else 0.25)

    def sample(name, lo, hi, log=False):
        base = math.log10(center[name]) if log else center[name]
        u = trial.suggest_float("offset_" + name, 0.0, 1.0)
        radius = (hi - lo) * scale
        left, right = max(lo, base - radius), min(hi, base + radius)
        v = left + (right - left) * u
        return 10 ** v if log else v

    params = {
        "preserve_good_behavior_weight": sample("preserve_good_behavior_weight", 0.0, 1.0),
        "steer_bad_behavior_weight": sample("steer_bad_behavior_weight", -4.0, 0.0, True),
        "overcorrect_relative_weight": sample("overcorrect_relative_weight", 0.0, 1.3),
        "neighbor_count": round(sample("neighbor_count", 1, neighbors)),
    }
    return parent, [
        {"slot": -1, "mode": row["mode"],
         "parameters": dict(params, start_layer_index=i, end_layer_index=i + 1)}
        if row["slot"] else {"slot": 0}
        for i, row in enumerate(rows)
    ]


def _fine(history, limit, records, seed):
    # Copy whole immutable per-layer decisions, including exact refitted weights.
    # An edit can remove a layer, change projection(s), or grow an interval.
    rng = random.Random(seed)
    ranked = _ranked(history, limit)
    used = {_signature(_plan(t)["layers"]) for t in history}
    for attempt in range(256):
        rank = 0 if attempt < 10 and len(history) % 4 else rng.randrange(min(5, len(ranked)))
        parent = ranked[rank]
        rows = list(_plan(parent)["layers"])
        active = [i for i, row in enumerate(rows) if row["slot"]]
        default_mode = rows[active[0]]["mode"]
        edges = {j for i in active for j in (i - 1, i + 1)
                 if 0 <= j < len(rows) and not rows[j]["slot"]}
        targets = active + sorted(edges)
        for i in rng.sample(targets, min(len(targets), rng.choice((1, 1, 2, 3)))):
            old = rows[i]
            mode = old.get("mode") or default_mode
            # The first two slots are shared profiles. Remaining slots were
            # selected by validation error for this particular layer.
            options = [_choice(records[i], j, mode) for j in range(1, len(records[i]["choices"]))]
            if old["slot"] and len(active) > 1:
                options.extend([{"slot": 0}] * 2)
            options.extend(_choice(records[i], 1, m) for m in COMPONENTS if m != mode)
            options.extend(_plan(t)["layers"][i] for t in ranked[:8] if _plan(t)["layers"][i]["slot"])
            rows[i] = rng.choice([option for option in options if option != old])
        if any(x["slot"] for x in rows) and _signature(rows) not in used:
            return parent, rows
    raise RuntimeError("No new layer combination found in the current neighborhood.")


def propose(trial, bank_id, records, limit, neighbors, seed):
    history = completed(trial.study)
    step = len(history)
    if step < 20:
        start, end, slot = INTERVALS[step]
        if len(records) == 40:
            # Retain the relative depths and half-open intervals of the 60-layer grid.
            start, end = (round(i * len(records) / 60) for i in (start, end))
        rows = [_choice(rec, slot if start <= i < end else 0, "attn")
                for i, rec in enumerate(records)]
        return StagedPlan(bank_id, 1, rows)
    if step < 40:
        stage = 2
        parent = list(_profiles(history, limit))[(step - 20) // 2]
        mode = ("mlp", "both")[step % 2]
        rows = [dict(x, mode=mode) if x["slot"] else x for x in _plan(parent)["layers"]]
    elif step < 70 or (step >= 100 and (step - 100) % 20 < 10):
        stage = 3
        parent, rows = _refit(trial, history, limit, neighbors, step - 40)
    else:
        stage = 4
        parent, rows = _fine(history, limit, records, (seed << 32) + step)
    return StagedPlan(bank_id, stage, rows, parent.user_attrs["index"])
