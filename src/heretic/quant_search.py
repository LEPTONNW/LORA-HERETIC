# SPDX-License-Identifier: AGPL-3.0-or-later
"""Budgeted mixed-precision search. Only selection measurements drive proposals."""
from __future__ import annotations

import hashlib
import json
import math
import time

from .quant_rco import transport as transport


# Soft limits include calibration. Never abort an export or publish a partial file.
MODES = {
    "balanced": dict(seconds=7200, reserve=600, choices=4, steps=(64, 48, 32, 16),
                     proposals=5, iterations=48, feedback=12),
    "high": dict(seconds=28800, reserve=1500, block_reserve=2700, kl_reserve=10800, choices=8, steps=(256, 128, 64, 32),
                 proposals=14, iterations=120, feedback=24),
}



def tiers(rows, schedule):
    def risk(row):
        estimates = row["types"]["IQ2_S"]
        return (estimates["validation"] + estimates["nmse"]) * row["influence"]

    ranked = sorted(rows, key=risk, reverse=True)
    return {row["name"]: schedule[sum(i >= len(rows)*p for p in (.1, .3, .7))]
            for i, row in enumerate(ranked)}


def feedback_weights(rows, history, round_no):
    """Attribute a bounded fraction of the observed KL delta to changed formats.

    This is a heuristic. With several simultaneous changes a KL difference
    is not a per-tensor causal estimate. Use layer drift for local evidence.
    """
    best = min(history, key=lambda m: m["rank"])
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
    return hashlib.sha256(json.dumps(plan["plan"], sort_keys=True).encode()).hexdigest()


class Search:
    def __init__(self, mode, started, rows, plan, solve, *, clock=time.monotonic):
        self.mode, self.config = mode, MODES[mode]
        self.started, self.clock = started, clock
        self.cutoff = (started + self.config["seconds"] - self.config["reserve"]
                       - self.config.get("block_reserve", 0) - self.config.get("kl_reserve", 0))
        self.rows, self.plan, self.solve = rows, plan, solve
        self.schedule = tiers(rows, self.config["steps"])
        self.history, self.seen, self.runs = [], set(), []
        self.done = "candidate_limit"
        self.raw = False
        self.audit = {}
        self.no_gain = 0
        self.best = None
        self.replay = 0
        self.first_stage = None
        self.solutions = []
        self.estimate = 0.
        self.winning_layout = None
        self.groups = None

    def expired(self):
        return not self.replay and self.clock() >= self.cutoff

    def policy(self, name):
        return dict(choices=self.config["choices"], steps=0 if self.raw else self.schedule[name],
                    expired=self.expired)

    def allocate(self, weights, round_no):
        config = dict(records=self.rows, weights=weights, expired=self.expired,
                      steps=self.config["feedback" if round_no else "iterations"],
                      round_no=round_no)
        if self.groups:
            config["groups"] = self.groups
        if round_no < len(self.solutions):
            out = self.solutions[round_no]
        else:
            out = self.solve(self.plan["profile"], self.plan["target"], search=config)
            self.solutions.append(out)
        self.runs.append(dict(round=round_no, steps=out["steps"],
                              dp_proxy=out["initial"]["objective"], dp_draws=out.get("dp_draws"),
                              samples=out.get("samples"),
                              best_proxy=out["best"]["objective"],
                              min_checkpoint=min(out["objectives"], default=None),
                              feedback_kl=min((h["rank"][0] for h in self.history),default=None)))
        if self.groups:
            self.runs[-1]["group_budgets"] = out["initial"]["group_budgets"]
        return out

    def propose(self):
        base = self.allocate([1.]*len(self.rows), 0)
        initial = base["initial"]
        has_iq = any(v in ("IQ2_S", "IQ3_S") for v in initial["plan"].values())
        if has_iq and not self.expired() and self.first_stage != "joint_gsq":
            self.raw = True
            yield "initial_dp", initial
            self.raw = False
        self.seen.add(fingerprint(initial))
        yield ("joint_gsq" if has_iq else "initial_dp"), initial
        # A distinct checkpoint is worth measuring even if the surrogate DP
        # wins. A KL comparison can reverse that ordering.
        development = base.get("development") if self.groups else self.plan.get("alternative")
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
            if len(self.history) >= self.config["proposals"]:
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
            changed = sum(size for size, row in zip(weights, self.rows)
                          if layout["plan"][row["name"]] != self.winning_layout[row["name"]])
            estimate = max(self.first_eval, estimate * (.3 + .7*changed/sum(weights)))
        return bool(self.replay) or self.cutoff - self.clock() > estimate

    def observe(self, layout, rank, quality, elapsed, evaluation):
        if self.raw:
            return
        if not self.history:
            self.first_eval = evaluation
        self.estimate = elapsed if len(self.history) < 2 else max(60., .6*self.estimate + .4*elapsed)
        drift = [x["selection_hidden_state_nmse"] for x in quality["layers"]]
        if not all(math.isfinite(x) and x >= 0 for x in drift):
            raise ValueError("Invalid selection drift")
        self.history.append(dict(rank=rank, plan=layout["plan"], drift=drift))
        if self.best is None or rank < self.best:
            self.no_gain, self.best = 0, rank
            self.winning_layout = layout["plan"]
        else:
            self.no_gain += 1

    def summary(self):
        return dict(mode=self.mode, time_limit_seconds=self.config["seconds"],
                    publication_reserve_seconds=self.config["reserve"],
                    joint_block_reserve_seconds=self.config.get("block_reserve", 0),
                    kl_reserve_seconds=self.config.get("kl_reserve", 0),
                    elapsed_seconds=round(self.clock()-self.started, 3),
                    stage_limit=self.config["proposals"], stop=self.done, runs=self.runs,
                    choices=self.config["choices"], matrix_step_limits=self.schedule,
                    method="IQ joint code/scale refinement and projected Adam with discrete DP",
                    feedback="selection KL and hidden-state drift during proxy search",
                    kl_backward="see kl_optimization" if self.mode == "high" else "off")
