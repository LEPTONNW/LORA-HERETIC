# SPDX-License-Identifier: AGPL-3.0-or-later
"""Use the standalone Refine optimizer after joint GSQ, with an immutable parent."""
from __future__ import annotations

import sys
from contextlib import contextmanager

from .quant_refine_mix import MODES, RECIPE
from .quant_refine_data import UNIT, UNITS

PRESETS = {"balanced":"refine", "high":"refine16", "high_plus":"refine24"}


def policy(mode, plus=False):
    name = PRESETS["high_plus" if plus else mode]
    return dict(mode=name, steps=MODES[name], recipe=RECIPE)


class PostJob:
    """Share the outer journal but never reuse its sealed incumbent as scratch."""
    def __init__(self, job):
        state = job.state
        cfg = state["post_recipe"]
        if state["args"][0] != "--quality" or cfg != policy(state["args"][1]):
            raise ValueError("Post-joint refinement recipe changed")
        self.parent = job
        self.folder, self.key = job.folder, job.key
        self.benchmark = job.benchmark
        if state.get("stage_best") or state.get("archive_pending") or state["slot"] not in ("a","b","c"):
            raise ValueError("Joint publication is incomplete")
        self.slots = dict(zip(("a","b"), (s for s in ("a","b","c") if s != state["slot"]), strict=True))
        anchor = dict(digest=state["digest"], slot=state["slot"], mode=cfg["mode"])
        self.state = state.setdefault("post_state", dict(
            identity=state["identity"], anchor=anchor, slot=None,
            kl_recipe=cfg["recipe"], refine_steps=cfg["steps"], scale_kl_recipe="ggml-scale-v1"))
        if (self.state["anchor"] != anchor or self.state["identity"] != state["identity"]
                or self.state["kl_recipe"] != cfg["recipe"] or self.state["refine_steps"] != cfg["steps"]):
            raise ValueError("Refinement checkpoint belongs to another parent")
        if self.state["slot"] not in (None, "a", "b"):
            raise ValueError("Invalid refinement slot")

    def path(self, name):
        if name.endswith(".part") and name != "codes.part":
            name = self.slots[name[:-5]]+".part"
        return self.parent.path(name)

    def other(self):
        return "b" if self.state["slot"] == "a" else "a"

    def seal(self, handle):
        return self.parent.seal(handle)

    def save(self, stage=None, **values):
        self.state.update(values)
        if stage:
            self.state["stage"] = stage
        status = self.state.get("stage", "refine 0/"+str(self.state["refine_steps"]))
        self.parent.save(status.replace("refine ", "scale KL ", 1), post_state=self.state)


@contextmanager
def _reference():
    # During joint GSQ, dense31.read may use the optional paired GGUF for some
    # matrices. Standalone Refine always reads the actual BF16 checkpoint.
    d = sys.modules.get("dense31")
    if not hasattr(d, "reference_store"):
        yield
        return
    paired = d.store
    d.store = d.reference_store
    try:
        yield
    finally:
        d.store = paired


def run(job, result):
    from . import quant_bench, quant_calibration, quant_refine, quant_resume
    from .project_paths import ROOT

    child = PostJob(job)
    state = job.state
    identity = state["identity"]
    config = state["post_recipe"]
    parent = job.path(state["slot"]+".part")
    prior = dict(id="joint-"+job.key, profile=identity["profile"], sha256=state["digest"],
                 plan=result["plan"], actual_bpw=result["actual_bpw"], target_bpw=result["target_bpw"],
                 quality=result["quality"])
    print(f"GGUF · post-joint {config['mode']} · {config['steps']} steps · "
          f"{config['steps']*UNITS*UNIT:,} tokens · parent {state['tag']}", flush=True)
    # Joint/06 are sealed. Their calibration arrays can be large on High+.
    for attr in ("high_plan", "joint_data", "kl_data"):
        if hasattr(job, attr):
            delattr(job, attr)
    job.post_active = True
    try:
        quant_resume.progress(phase="Scale", done=4*len(child.state.get("refine_history",[])), total=config["steps"])
        quant_calibration.prepare(child, ROOT/identity["source"], "high")
        quant_bench._validate_resume(child)
        with _reference():
            path, proposal = quant_refine.refine(child, prior, None, embedded=parent)
    finally:
        job.post_active = False
    slot = path.stem
    if slot not in child.slots.values() or path != job.path(slot+".part"):
        raise ValueError("Refinement returned an invalid output slot")
    return slot, proposal
