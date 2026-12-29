# SPDX-License-Identifier: AGPL-3.0-or-later
"""Budgeted mixed-precision search. Only selection measurements drive proposals."""
from __future__ import annotations

import hashlib
import json
import math
import time

from .quant_rco import transport as transport
from . import quant_gemma as gemma


# Soft limits include calibration. Never abort an export or publish a partial file.
MODES = {
    # Seven allocation candidates and one selective block refinement.
    "balanced": dict(seconds=5*3600, reserve=600, block_reserve=1800,
                     choices=(6, 5, 4, 4), steps=(96, 64, 32, 16),
                     proposals=7, iterations=96, feedback=24, blocks=6),
    "high": dict(seconds=10*3600, reserve=1500, block_reserve=2700, kl_reserve=10800, choices=8, steps=(256, 128, 64, 32),
                 proposals=14, iterations=120, feedback=24),
}



def _risk(row, fmt):
    estimates = row["types"][fmt]
    value = (estimates["validation"] + estimates["nmse"]) * row["influence"]
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid sensitivity for {row['name']} at {fmt}")
    return value


def tiers(rows, schedule, assignment=None):
    # HQ keeps its original ordering so saved jobs can replay their encodings.
    if assignment is None:
        ranked = sorted(rows, key=lambda row: _risk(row, "IQ2_S"), reverse=True)
    else:
        eligible = [r for r in rows if assignment[r["name"]] in ("IQ2_S", "IQ3_S")]
        ranked = sorted(eligible, key=lambda r: _risk(r, assignment[r["name"]]), reverse=True)
    return {row["name"]: schedule[sum(i >= len(ranked)*p for p in (.1, .3, .7))]
            for i, row in enumerate(ranked)}


def sensitive_blocks(rows, assignment, layers, limit):
    """Combine assigned-format risk with newly accumulated selection drift."""
    risk = [0.] * len(layers)
    for row in rows:
        i = row["layer"]
        if i == len(layers):  # Tied input/output embedding.
            continue
        risk[i] += _risk(row, assignment[row["name"]])
    drift = [x["selection_hidden_state_nmse"] for x in layers]
    jump = [max(0., v - (drift[i-1] if i else 0.)) for i, v in enumerate(drift)]
    peak_risk, peak_jump = max(risk) or 1., max(jump) or 1.
    scores = [r / peak_risk + j / peak_jump for r, j in zip(risk, jump, strict=True)]
    return sorted(sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:limit])


def feedback_weights(rows, history, round_no):
    """Attribute a bounded fraction of the selection score delta to changed formats.

    This is a heuristic. With several simultaneous changes a KL difference
    is not a per-tensor causal estimate. Use layer drift for local evidence.
    """
    best = min((h for h in history if h.get("promoted", True)), key=lambda m: m["rank"])
    head = best["plan"].get(gemma.HEAD)
    if head in gemma.HEADS:
        # A change to every input and output token confounds layer feedback.
        history = [h for h in history if h["plan"][gemma.HEAD] == head
                   and h.get("embedding_imatrix", True) == best.get("embedding_imatrix", True)]
    kl = best["rank"][0]
    drift = best["drift"]
    pressure = (kl/(kl+.1)) * (1 + .25*round_no)
    weights = []
    for row in rows:
        i, name = row["layer"], row["name"]
        jump = 0.
        if i < len(drift):
            prev = drift[i-1] if i else 0.
            jump = max(0., drift[i]-prev)/max(drift[i], 1e-6)
        target = best["plan"][name]
        adjustments = []
        for other in history:
            alt = other["plan"][name]
            if alt == target:
                continue
            delta = (other["rank"][0]-kl)/max(kl, 1e-6)
            direction = row["types"][alt]["validation"] - row["types"][target]["validation"]
            if direction:
                adjustments.append(math.copysign(min(.5, delta), direction))
        correction = sum(adjustments)/max(1, len(adjustments))
        weights.append(min(4., max(.5, 1 + pressure*jump + correction)))
    return weights


def fingerprint(plan):
    digest = hashlib.sha256(json.dumps(plan["plan"], sort_keys=True).encode())
    if plan.get("embedding_imatrix") is False:
        digest.update(b"/plain-embedding")
    return digest.hexdigest()


class Search:
    def __init__(self, mode, started, rows, plan, solve, *, clock=time.monotonic, seconds=None):
        self.mode, self.config = mode, MODES[mode]
        if seconds is not None:
            self.config = dict(self.config, seconds=seconds)
        self.started, self.clock = started, clock
        self.cutoff = (started + self.config["seconds"] - self.config["reserve"]
                       - self.config.get("block_reserve", 0) - self.config.get("kl_reserve", 0))
        self.rows, self.plan, self.solve = rows, plan, solve
        self.schedule = {} if mode == "balanced" else tiers(rows, self.config["steps"])
        self.winning_schedule = {}
        self.reencode = set()
        self.history, self.seen, self.runs = [], set(), []
        self.done = "candidate_limit"
        self.raw = False
        self.audit = {}
        self.no_gain = 0
        self.best = None
        self.bounded = False
        self.acceptance_policy = None
        self.archive_fast = None
        self.replay = 0
        self.first_stage = None
        self.policies = None
        self.floors = None
        self.solutions = []
        self.estimate = 0.
        self.winning_layout = None
        self.groups = None
        self.dual = plan.get("embedding_policy") == gemma.policy()
        self.fast_seed = None
        self.embedding_imatrix = True
        self.fast_rows = rows
        self.fast_extras = 0
        self.draw_limit = None
        self.winning_drift = None
        self.winning_floors = None

    def expired(self):
        return not self.replay and self.clock() >= self.cutoff

    def prepare_layout(self, assignment):
        if self.policies is not None:
            self.schedule = {key:self.policies[fmt][key]["steps"] for key,fmt in assignment.items()
                             if fmt in self.policies}
            self.reencode = set()
            return
        if self.mode == "balanced":
            self.schedule = tiers(self.rows, self.config["steps"], assignment)
            # Never reuse a tensor whose dtype stayed the same but whose tier changed.
            self.reencode = {k for k, v in self.schedule.items() if self.winning_schedule.get(k) != v}

    def policy(self, name, fmt=None):
        if self.policies is not None:
            return dict(self.policies[fmt][name], expired=None, fast_reference=self.raw)
        choices = self.config["choices"]
        if self.mode == "balanced":
            choices = choices[self.config["steps"].index(self.schedule[name])]
        return dict(choices=choices, steps=0 if self.raw else self.schedule[name],
                    expired=self.expired)

    def allocate(self, weights, round_no):
        config = dict(records=self.rows, weights=weights, expired=self.expired,
                      steps=self.config["feedback" if round_no else "iterations"],
                      round_no=round_no)
        if self.groups:
            config["groups"] = self.groups
            if self.draw_limit:
                config["draw_limit"] = self.draw_limit
        if self.dual:
            config.update(embedding_type=self.fast_seed[gemma.HEAD],
                          seed_plan=self.fast_seed, projection_floors=self.floors)
        elif self.policies is not None:
            config["projection_floors"] = self.floors
        if round_no < len(self.solutions):
            out = self.solutions[round_no]
            if self.dual and not round_no and out["initial"]["plan"] != self.fast_seed:
                raise ValueError("Saved RCO seed differs from the measured Fast winner")
        else:
            out = self.solve(self.plan["profile"], self.plan["target"], search=config)
            if self.policies is not None:
                out["projection_floors"] = config["projection_floors"]
            self.solutions.append(out)
        if self.policies is not None:
            self.floors = out["projection_floors"]
            if round_no == 0:
                from .quant_guard import PROJECTIONS
                attn, mlp = (sum(k.endswith(suffix) for k in self.floors) for suffix in PROJECTIONS)
                print(f"RCO · {out['initial']['payload_bpw']:.6f} bpw · "
                      f"protected Attention O {attn} · MLP Down {mlp}", flush=True)
        self.runs.append(dict(round=round_no, steps=out["steps"],
                              dp_proxy=out["initial"]["objective"], dp_draws=out.get("dp_draws"),
                              samples=out.get("samples"),
                              best_proxy=out["best"]["objective"],
                              min_checkpoint=min(out["objectives"], default=None),
                              feedback_kl=min((h["mean_kl"] for h in self.history),default=None)))
        if self.groups:
            self.runs[-1]["group_budgets"] = out["initial"]["group_budgets"]
        if "draws_by_step" in out:
            self.runs[-1].update(draw_limit=out["draw_limit"],draws_by_step=out["draws_by_step"])
        return out

    def propose(self):
        from .quant_guard import OUTPUT_FIRST
        if self.dual:
            from .quant_fast import plans
            self.floors = self.plan["projection_floors"]
            self.raw = True
            def winner():
                return self.winning_layout[gemma.HEAD], self.winning_drift, self.embedding_imatrix
            for tag, plan in plans(self.plan, winner, self.fast_rows, self.solve,
                                   q4_first=self.acceptance_policy == OUTPUT_FIRST):
                self.fast_extras += int("fast_variant" in plan)
                yield tag, gemma.with_groups(plan, self.rows, self.groups)
            self.raw = False
            self.fast_seed = self.winning_layout
            if self.archive_fast:
                self.archive_fast()
            if self.winning_floors is not None:
                self.floors = self.winning_floors
            print(f"RCO · Fast winner · {self.fast_seed[gemma.HEAD]} · "
                  f"selection KL {self.best[1]:.6f}", flush=True)
        base = self.allocate([1.]*len(self.rows), 0)
        initial = base["initial"]
        has_iq = any(v in ("IQ2_S", "IQ3_S") for v in initial["plan"].values())
        if (not self.dual and has_iq and (self.policies is not None or not self.expired())
                and self.first_stage != "joint_gsq"):
            self.raw = True
            yield "fast_reference" if self.policies is not None else "initial_dp", initial
            self.raw = False
            if self.archive_fast and self.policies is not None:
                self.archive_fast()
        self.seen.add(fingerprint(initial))
        yield ("joint_gsq" if has_iq else "initial_dp"), initial
        # A distinct checkpoint is worth measuring even if the surrogate DP
        # wins. A KL comparison can reverse that ordering.
        development = (base.get("development") if self.dual or self.groups or self.policies is not None
                       else self.plan.get("alternative"))
        for tag, candidates in (("rco", (base["best"], base["checkpoint"])),
                                ("development", (development,))):
            for candidate in candidates:
                if candidate and fingerprint(candidate) not in self.seen:
                    if not self.affordable(candidate):
                        self.done = "time_budget"
                        return
                    self.seen.add(fingerprint(candidate))
                    yield tag, candidate
                    break
            else:
                self.runs.append(dict(stage=tag, skipped="no_distinct_assignment"))
        for i in range(1, self.config["proposals"]+1):
            if len(self.history) >= self.config["proposals"] + self.fast_extras:
                return
            if not self.affordable():
                self.done = "time_budget"
                return
            if i > 1 and self.no_gain >= 4 and (self.mode != "high" or len(self.history) >= 8):
                self.done = "plateau"
                return
            weights = feedback_weights(self.rows, self.history, i)
            update = self.allocate(weights, i)
            for candidate in (update["best"], update["initial"], update["checkpoint"]):
                if candidate and fingerprint(candidate) not in self.seen:
                    if not self.affordable(candidate):
                        self.done = "time_budget"
                        return
                    self.seen.add(fingerprint(candidate))
                    yield f"kl_{i:02}", candidate
                    break
            else:
                self.done = "no_distinct_assignment"
                return

    def affordable(self, layout=None):
        # Later exports copy identical tensors from the incumbent. Reserve the
        # measured evaluation cost, and amortize encoding only over changed weights.
        estimate = self.estimate
        if layout is not None and self.winning_layout and len(self.history) == 1:
            weights = [row.get("n", 1) for row in self.rows]
            tiers_changed = set()
            if self.mode == "balanced" and self.policies is None:
                schedule = tiers(self.rows, self.config["steps"], layout["plan"])
                tiers_changed = {k for k, v in schedule.items() if self.winning_schedule.get(k) != v}
            changed = sum(size for size, row in zip(weights, self.rows)
                          if row["name"] in tiers_changed or
                          layout["plan"][row["name"]] != self.winning_layout[row["name"]])
            estimate = max(self.first_eval, estimate * (.3 + .7*changed/sum(weights)))
        return bool(self.replay) or self.cutoff - self.clock() > estimate

    def observe(self, layout, rank, quality, elapsed, evaluation):
        from .quant_guard import bounded_promotion, promotion
        from .quant_policy import aligned
        if self.raw and self.policies is None and not self.dual:
            return
        if not self.history:
            self.first_eval = evaluation
        self.estimate = elapsed if len(self.history) < 2 else max(60., .6*self.estimate + .4*elapsed)
        drift = [x["selection_hidden_state_nmse"] for x in quality["layers"]]
        if not all(math.isfinite(x) and x >= 0 for x in drift):
            raise ValueError("Invalid selection drift")
        strict = aligned() and ("fast_variant" in layout or layout.get("embedding_imatrix") is False or
                                (not self.raw and self.policies is not None))
        if self.bounded:
            initial = self.history[0]["rank"] if self.history else None
            promoted = bounded_promotion(rank, self.best, initial, policy=self.acceptance_policy)["passed"]
        else:
            promoted, _ = promotion(rank, self.best, strict=strict)
        weighted = layout.get("embedding_imatrix", True) if self.raw else self.embedding_imatrix
        self.history.append(dict(rank=rank, plan=layout["plan"], drift=drift, promoted=promoted,
                                 embedding_imatrix=weighted,
                                 mean_kl=rank[1] if self.mode == "balanced" or self.policies or self.dual else rank[0]))
        if promoted:
            if self.raw and self.dual:
                self.winning_floors = layout.get("projection_floors")
            self.embedding_imatrix = weighted
            self.winning_drift = drift
            self.no_gain, self.best = 0, rank
            self.winning_layout = layout["plan"]
            self.winning_schedule = self.schedule
        else:
            self.no_gain += 1
        return promoted

    def summary(self):
        return dict(mode=self.mode, time_limit_seconds=self.config["seconds"],
                    publication_reserve_seconds=self.config["reserve"],
                    joint_block_reserve_seconds=self.config.get("block_reserve", 0),
                    kl_reserve_seconds=self.config.get("kl_reserve", 0),
                    elapsed_seconds=round(self.clock()-self.started, 3),
                    stage_limit=self.config["proposals"] + self.fast_extras, stop=self.done, runs=self.runs,
                    choices=self.config["choices"], matrix_step_limits=(
                        self.winning_schedule if self.mode == "balanced" or self.policies else self.schedule),
                    method="IQ joint code/scale refinement and projected Adam with discrete DP",
                    feedback=("selection mean/P95 KL score and hidden-state drift" if self.mode == "balanced"
                              else "selection KL and hidden-state drift during proxy search"),
                    kl_backward="see kl_optimization" if self.mode == "high" else "off")
