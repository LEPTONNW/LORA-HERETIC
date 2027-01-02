# SPDX-License-Identifier: AGPL-3.0-or-later
"""Adaptive, length-aware expert gain updates for the Qwen4 W4A16 path."""
from __future__ import annotations

import math

import torch

from .qwen4_refine_data import SHAPE, UNIT, RECIPE

INITIAL_LR = .0005
RANK_WEIGHT = .05
PAIR_LIMIT = .002
SLOTS = tuple(f"length{width}" for width,_ in SHAPE)
SNAPS = tuple(f"candidate{i}" for i in range(4))
EXTRA = {*SLOTS, *SNAPS, "proposal_moment"}


def initialize(state,tensors,graph):
    from .qwen4_refine_eval import step_check

    graph.rank_weight = RANK_WEIGHT
    if "policy" in state:
        if state["policy"] != RECIPE or not EXTRA.issubset(tensors):
            raise ValueError("Incompatible adaptive refinement checkpoint")
        return
    base = step_check(graph,state["best_slot"],tensors["best"],"initial check")
    for key in EXTRA:
        tensors[key] = (tensors["best"].clone() if key in SNAPS
                        else torch.zeros_like(tensors["grad"]))
    state.update(policy=RECIPE,control=base,control_best=base,control_slot=state["best_slot"],
                 control_step=0,full_step=0,backoff=1.,snapshots=[],checks=[])


def _pair_limit(before, change, lr):
    """Bound both the per-step movement and the cumulative up*down product."""
    # In log space the product is a sum. Shrink the proposed movement only,
    # so this projection cannot move an expert excluded by the filter.
    move = change[:,1:].sum(dim=1)
    initial = before[:,1:].log().sum(dim=1)
    budget = (PAIR_LIMIT-initial*move.sign()).clamp(min=0.,max=lr)
    factor = (budget/move.abs().clamp_min(1e-15)).clamp_max(1.)
    change[:,1:] *= factor.unsqueeze(1)


@torch.no_grad()
def propose(tensors,step,steps,backoff):
    # Each sum came from disjoint contexts and used the same token denominator.
    parts = torch.stack([tensors[name] for name in SLOTS])
    raw = parts.sum(0)
    if not torch.isfinite(parts).all():
        raise ValueError("Non-finite length gradient")
    strength = parts.abs().sum(0)
    sign = raw.sign()
    agree = (parts.sign()==sign).sum(0)
    coherence = raw.abs()/strength.clamp_min(1e-20)
    # Absolute log-gain derivative gives a first-order sensitivity estimate.
    # Eliminate weak signals and disagreement, damp unusually sensitive outliers.
    center = strength.median(-1,keepdim=True).values.clamp_min(1e-20)
    reliable = ((strength>=center) & (agree>=3) & (coherence>=.60)
                & (parts[-1]*raw>0))
    moment = tensors["proposal_moment"]
    moment.copy_(tensors["moment"]).lerp_(raw,.2)
    direction = torch.lerp(moment,raw,.5)
    reliable &= direction*raw>0
    decay = .25+.75*(1+math.cos(math.pi*step/max(1,steps-1)))/2
    lr = INITIAL_LR*decay*backoff
    scale = (2*center/strength.clamp_min(1e-20)).sqrt().clamp_max(1.)
    change = -lr*direction.sign()*coherence*scale*reliable.float()
    current = tensors["current"]
    _pair_limit(current,change,lr)
    proposal = (current*change.exp()).clamp(.95,1.05)
    if not torch.isfinite(proposal).all():
        raise ValueError("Invalid expert gain update")
    return proposal,dict(lr=lr,eligible=int(reliable.sum()),changed=int((proposal!=current).sum()),
                         total=current.numel(),max_pair_delta=float(
                             (proposal[:,1]*proposal[:,2]-1).abs().max()))


def passed(previous,candidate):
    for key in ("metrics","long_context_8192_plus"):
        a,b = previous[key],candidate[key]
        if a["positions"]!=b["positions"] or previous["sequences"]!=candidate["sequences"]:
            raise ValueError("Step control inputs changed")
        if not (b["kl_divergence"]<=a["kl_divergence"] and b["top1_matches"]>=a["top1_matches"]):
            return False
    return candidate["metrics"]["kl_divergence"] < previous["metrics"]["kl_divergence"]


def reduce_lr(state):
    state["backoff"] = max(1/32,state["backoff"]*.5)


def reserve_host(graph,tokens):
    """A single long sequence cannot be shortened to fit the activation tape."""
    from .quant_sampling import host_room
    pages = graph.experts
    if getattr(pages,"cache_limit",1)<=1:
        return
    pending = max(0,pages.cache_limit-len(pages.cache))*graph.shape.layer_bytes
    tape = tokens*graph.shape.hidden*graph.rt.config.hc_count*2*(graph.shape.layers+5)
    if pending+tape > host_room(90):
        # Free reloadable host pages first. Keep a single layer until the next
        # program launch instead of refilling the cache between long passes.
        pages.cache.clear()
        pages.cache_limit = 1
        print("Refine · host memory reserved for long contexts · streaming expert pages",flush=True)


def update(graph,state,tensors,ids,job):
    from .qwen4_refine import _capacity, _checkpoint, _hessian, quant_resume
    from .qwen4_refine_data import group_at
    from .qwen4_refine_eval import step_check

    step = state["step"]
    if step%8==4 and not state["row"]:
        _hessian(graph,state,tensors,ids,job)
    while state["row"]<len(ids):
        group,count = group_at(ids,state["row"],_capacity(graph))
        width = group.shape[1]//UNIT
        label = f"Refine · KL {step+1}/{state['steps']} · {count*UNIT:,}/{ids.numel():,}"
        print(f"{label} · BF16 → W4A16 FWD/BWD · {width}K × {len(group)}",flush=True)
        reserve_host(graph,group.numel())
        loss,grad = graph.gradient(group,state["slot"],tensors["current"],ids.numel())
        tensors[f"length{width}"].add_(grad)
        state["loss"] += loss
        state["row"] = count
        if not math.isfinite(state["loss"]):
            raise ValueError("Invalid calibration KL")
        # The last gradient must survive interruption during the control pass.
        _checkpoint(job,state,tensors,label)
        print(f"{label} · calibration KLD {state['loss']*len(ids)/count:.7f}",flush=True)

    proposal,stats = propose(tensors,step,state["steps"],state["backoff"])
    key = SNAPS[step%4]
    tensors[key].copy_(proposal)
    quality = step_check(graph,state["slot"],proposal,f"check {step+1}")
    ok = passed(state["control"],quality)
    trial = dict(step=step+1,key=key,slot=state["slot"],parent=state["control_step"],
                 accepted=ok,quality=quality,**stats)
    state["snapshots"].append(trial)
    state["checks"].append(trial)
    if ok:
        state.update(control=quality,control_slot=state["slot"],control_step=step+1)
        tensors["current"].copy_(proposal)
        tensors["moment"].copy_(tensors["proposal_moment"])
    else:
        # The live tensors still contain the previous winning gains and momentum.
        state["slot"] = state["control_slot"]
        reduce_lr(state)
    for name in SLOTS:
        tensors[name].zero_()
    state["updates"].append(dict(step=step+1,tokens=ids.numel(),kl=state["loss"],**stats))
    state.update(step=step+1,row=0,loss=0.)
    metrics = quality["metrics"]
    label = (f"Refine · check {step+1}/{state['steps']} · KLD {metrics['kl_divergence']:.6f} · "
             f"Top-1 {metrics['top1_agreement_pct']:.3f}% · LR {stats['lr']:.2g} · "
             f"{stats['changed']}/{stats['total']} · " +
             ("accepted" if ok else f"restore #{state['control_step']} · LR × {state['backoff']:.4f}"))
    print(label,flush=True)
    _checkpoint(job,state,tensors,label)
    quant_resume.progress(phase="Refine",done=step+1,total=state["steps"])


def check_full(parent,quality):
    from .quant_block_guard import selection_passes

    def selection(q):
        # Leave the legacy 128k summary untouched. Only the long-context veto
        # uses all 16 documents (the original two plus 14 disjoint additions).
        split = q["selection"]
        ext = split["expanded_long"]
        return dict(split,long_context_8192_plus=ext["long_context_8192_plus"])
    if (parent["selection"]["expanded_long"]["token_ids_sha256"] !=
            quality["selection"]["expanded_long"]["token_ids_sha256"]):
        raise ValueError("Long-context comparison inputs changed")
    return selection_passes(selection(parent),selection(quality))


def finish(graph,state,tensors,job,folder,token_id):
    """Try the best local winner first, then earlier winners on a failed full check."""
    from .qwen4_refine import _checkpoint, _compact
    from .qwen4_refine_eval import evaluate

    step = state["step"]
    snaps = state["snapshots"]
    if not snaps:
        raise ValueError("Missing step validation records")
    tag = f"round-{(step-1)//8+1}-" + ("scale" if step%8 else "hessian-kl")
    candidates = [e for e in reversed(snaps) if e["accepted"]]
    if not candidates:
        # Keep an evaluated proposal for the separate-output contract. It cannot
        # become a parent when it failed the independent step check.
        candidates = [min(snaps,key=lambda e:e["quality"]["metrics"]["kl_divergence"])]
    prior_checks = state.setdefault("attempted",[])
    for entry in candidates:
        if entry["step"] in prior_checks:
            continue
        label = tag if entry["step"]==step else f"{tag}-step-{entry['step']}"
        slot = entry["slot"]
        gains = tensors[entry["key"]]
        graph.release_cache()
        quality = evaluate(graph,folder,token_id,job,slot,gains,label)
        graph.release_cache()
        full_ok = check_full(state["best"],quality)
        ok = full_ok and entry["accepted"]
        seals = (state["best_seals"] if slot==state["best_slot"] else state["probe"]["seals"])
        record = dict(tag=label,step=step,source_step=entry["step"],parent=state["best_tag"],
                      full_pass=full_ok,step_pass=entry["accepted"],accepted=ok,**_compact(quality))
        state["comparisons"].append(record)
        if ok:
            state.pop("unaccepted",None)
            state.update(best=quality,best_slot=slot,best_tag=label,best_seals=seals,
                         control_best=entry["quality"],full_step=entry["step"])
            tensors["best"].copy_(gains)
            break
        reduce_lr(state)
        if state["best_tag"]=="baseline":
            reserved = state.get("unaccepted")
            def rank(q):
                m=q["selection"]["metrics"]
                return m["kl_divergence"],-m["top1_matches"],m["kl_p95"]
            if not reserved or rank(quality)<rank(reserved["quality"]):
                state["unaccepted"] = dict(tag=label,slot=slot,seals=seals,quality=quality)
                tensors["reserve"].copy_(gains)
        prior_checks.append(entry["step"])
        _checkpoint(job,state,tensors,f"Refine · {label} · full check failed, restoring")
    state.pop("attempted",None)
    state.pop("probe",None)
    state.update(snapshots=[],slot=state["best_slot"],control=state["control_best"],
                 control_slot=state["best_slot"],control_step=state["full_step"])
    tensors["current"].copy_(tensors["best"])
    tensors["moment"].zero_()
    label = f"Refine · {tag} · retained {state['best_tag']} · step {state['full_step']}"
    print(label,flush=True)
    _checkpoint(job,state,tensors,label)
