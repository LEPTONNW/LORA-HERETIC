# SPDX-License-Identifier: AGPL-3.0-or-later
"""Private W4A16 code slots, alternating KL checkpoints and immutable dual export."""
from __future__ import annotations

import hashlib
import json
import math
import os

from . import disk_guard, quant_resume, qwen4_nvfp4 as nv
from .quant_refine_mix import MODES

LENGTH = 1024
WINDOWS = 500
HESSIAN_WINDOWS = 16
LR = .001


def _calibration(job, folder, token_id, steps):
    import torch
    from .project_paths import ROOT
    from .quant_plus_mix import collect_mix

    cache = ROOT/"cache"/"gsq-plus"
    if cache.resolve() != cache:
        raise ValueError("Invalid calibration path")
    cache.mkdir(parents=True,exist_ok=True)
    count = steps*WINDOWS
    quant_resume.progress(phase="Cal",done=0,total=count)
    ids, _, _, _, sources, topics, _ = collect_mix(
        folder/"tokenizer-compat",cache,token_id,count,"Refine",unique_refine=True)
    if ids.shape != (count,LENGTH):
        raise ValueError("Incomplete W4A16 calibration")
    info = dict(windows=count,length=LENGTH,steps=steps,tokens=ids.size,
                tokens_per_step=LENGTH*WINDOWS,sha256=hashlib.sha256(ids).hexdigest(),
                sources=sources,topics=dict(topics))
    old = job.state.get("kl_calibration")
    if old and (old["sha256"]!=info["sha256"] or old["steps"]!=steps):
        raise ValueError("W4A16 calibration tokens changed")
    job.save(kl_calibration=info)
    quant_resume.progress(phase="Cal",done=count,total=count)
    return torch.from_numpy(ids).long().view(steps,WINDOWS,LENGTH)


def _checkpoint(job, state, tensors, label):
    from safetensors.torch import save_file

    idx = 1 - state.get("index", 0)
    path = job.path(f"scale{idx}.bin")
    disk_guard.check(path)
    save_file({k:v.detach().cpu().contiguous() for k,v in tensors.items()},path)
    with path.open("r+b") as fp:
        os.fsync(fp.fileno())
    state.update(index=idx,digest=nv.digest(path))
    job.save(label,w4a16=state)


def _restore(job, graph, steps):
    import torch
    from safetensors.torch import load_file

    shape = (graph.shape.layers,3,graph.shape.experts)
    state = job.state.get("w4a16")
    if state is None:
        state = dict(step=0,row=0,loss=0.,best_slot=None,slot=None,best_tag="baseline",
                     steps=steps,updates=[],comparisons=[],best_seals=[])
        return state, {k:torch.full(shape,v,device=graph.device) for k,v in
                       (("best",1.),("current",1.),("moment",0.),("grad",0.),("reserve",1.))}
    path = job.path(f"scale{state['index']}.bin")
    if (state["steps"] != steps or not 0 <= state["step"] <= steps or
            not 0 <= state["row"] < WINDOWS or nv.digest(path) != state["digest"]):
        raise ValueError("W4A16 optimizer checkpoint mismatch")
    tensors = load_file(path,device="cpu")
    if set(tensors)!={"current","best","moment","grad","reserve"} or any(
            t.shape!=shape or t.dtype!=torch.float32 or not t.isfinite().all() for t in tensors.values()):
        raise ValueError("Corrupt W4A16 optimizer state")
    for key in ("current","best","reserve"):
        if not (tensors[key].amin()>=.95 and tensors[key].amax()<=1.05):
            raise ValueError("Invalid W4A16 gain")
    if state["best_slot"] is not None:
        if len(state["best_seals"])!=shape[0]:
            raise ValueError("Incomplete W4A16 incumbent")
        graph.experts.verify(state["best_slot"],state["best_seals"])
    reserved = state.get("unaccepted")
    if reserved and reserved["slot"]:
        if state["best_tag"]!="baseline" or len(reserved["seals"])!=shape[0]:
            raise ValueError("Incomplete W4A16 comparison candidate")
        graph.experts.verify(reserved["slot"],reserved["seals"])
    probe = state.get("probe")
    if probe and probe["seals"]:
        graph.experts.verify(probe["slot"],probe["seals"])
    return state, {k:v.to(graph.device) for k,v in tensors.items()}


def _hessian(graph, state, tensors, ids, job):
    """First windows of the second half of each round, also used in its KL pass."""
    import torch
    from .qwen4_pack import raw

    old = state["best_slot"]
    protected = old or state.get("unaccepted",{}).get("slot")
    target = "b" if protected=="a" else "a"
    probe = state.setdefault("probe",dict(slot=target,seals=[]))
    if probe["slot"]!=target:
        raise ValueError("Stale W4A16 Local-Hessian slot")
    start = len(probe["seals"])
    if start == graph.shape.layers:
        state["slot"] = target
        return
    batches = graph.inputs([(x,torch.ones_like(x)) for x in ids[:HESSIAN_WINDOWS].split(2)])
    if start:
        data = bytearray(job.path(f"qwen4-cal-{start%2}.bin").read_bytes())
        if hashlib.sha256(data).hexdigest()!=probe["hidden"]:
            raise ValueError("W4A16 calibration activations changed")
        width = graph.shape.hidden * graph.rt.config.hc_count
        hidden = list(torch.frombuffer(data,dtype=torch.bfloat16).view(-1,LENGTH,width).split(2))
        if len(hidden)!=len(batches):
            raise ValueError("Missing W4A16 Hessian activations")
        del data
    else:
        hidden = graph.start(batches)
    for i in range(start,graph.shape.layers):
        row = graph.hessian_layer(i,hidden,batches,slot=old,target=target,gains=tensors["best"])
        digest = hashlib.sha256()
        with job.path(f"qwen4-cal-{(i+1)%2}.bin").open("wb") as fp:
            for x in hidden:
                payload = raw(x)
                fp.write(payload)
                digest.update(payload)
            fp.flush()
            os.fsync(fp.fileno())
        probe["seals"].append(row)
        probe["hidden"] = digest.hexdigest()
        text = f"Refine · KL {state['step']}/{state['steps']} · Local-Hessian {i+1}/{graph.shape.layers}"
        print(f"{text} · codes {row['codes']:,} · FP8 scales {row['scales']:,}",flush=True)
        job.save(text,w4a16=state)
    state["slot"] = target


def _capacity(graph):
    # CPU holds the input to each decoder block until its VJP. Leave room for
    # the file cache, logits, BF16 reference, and systems sharing GPU memory.
    from .quant_sampling import host_room
    cost = (graph.shape.layers+5)*graph.shape.hidden*graph.rt.config.hc_count*2*LENGTH
    return max(1,min(64,int(host_room(80)*.55)//cost))


def _update(graph, state, tensors, ids, job):
    from .quant_block import lion_step

    step = state["step"]
    if step%8==4 and state["row"]==0:
        _hessian(graph,state,tensors,ids,job)
    while state["row"]<len(ids):
        start = state["row"]
        group = ids[start:start+_capacity(graph)]
        count = start+len(group)
        label = f"Refine · KL {step+1}/{state['steps']} · {count*LENGTH:,}/{ids.numel():,}"
        print(f"{label} · BF16 → W4A16 FWD/BWD",flush=True)
        loss, gradient = graph.gradient(group,state["slot"],tensors["current"],ids.numel())
        tensors["grad"].add_(gradient)
        state["loss"] += loss
        state["row"] = count
        if count < len(ids):
            _checkpoint(job,state,tensors,label)
        print(f"{label} · calibration KLD {state['loss']*len(ids)/count:.7f}",flush=True)
    if not math.isfinite(state["loss"]):
        raise ValueError("Invalid calibration KL")
    gains = tensors["current"]
    gains.grad = tensors["grad"]
    lion_step({"experts":gains},{"experts":tensors["moment"]},LR)
    tensors["grad"].zero_()
    state["updates"].append(dict(step=step+1,tokens=ids.numel(),kl=state["loss"]))
    state.update(row=0,loss=0.,step=step+1)
    _checkpoint(job,state,tensors,f"Refine · KL {step+1}/{state['steps']}")
    quant_resume.progress(phase="Refine",done=step+1,total=state["steps"])


def _compact(quality):
    return dict(selection=quality["selection"]["metrics"],
                selection_long=quality["selection"]["long_context_8192_plus"],
                report_metrics=quality["metrics"],harmless_alpaca=quality["harmless_alpaca"],
                report_mean_hidden_nmse=sum(x["hidden_state_nmse"] for x in quality["layers"])/len(quality["layers"]))


def _validate(graph,state,tensors,job,folder,token_id):
    from .quant_block_guard import selection_passes
    from .qwen4_refine_eval import evaluate

    step = state["step"]
    if step == 0:
        tag = "baseline"
    else:
        tag = f"round-{(step-1)//8+1}-" + ("scale" if step%8 else "hessian-kl")
    quality = evaluate(graph,folder,token_id,job,state["slot"],tensors["current"],tag)
    accepted = not step or selection_passes(state["best"]["selection"],quality["selection"])
    entry = dict(tag=tag,step=step,parent=state["best_tag"],accepted=accepted,**_compact(quality))
    probe = state.pop("probe", None)
    if probe:
        entry["proposed_changes"] = {k:sum(v[k] for v in probe["seals"]) for k in ("codes","scales")}
    if accepted:
        state.pop("unaccepted",None)
        if probe:
            state["best_seals"] = probe["seals"]
        state.update(best=quality,best_slot=state["slot"],best_tag=tag)
        tensors["best"].copy_(tensors["current"])
    else:
        # Standalone Refine always saves an evaluated proposal separately.
        # A failed proposal can never become the training parent.
        if state["best_tag"]=="baseline":
            def rank(point):
                m = point["selection"]["metrics"]
                return m["kl_divergence"], -m["top1_matches"], m.get("kl_p95",0)
            reserved = state.get("unaccepted")
            if not reserved or rank(quality) < rank(reserved["quality"]):
                state["unaccepted"] = dict(tag=tag,quality=quality,slot=state["slot"],
                                           seals=probe["seals"] if probe else [])
                tensors["reserve"].copy_(tensors["current"])
        state["slot"] = state["best_slot"]
        tensors["current"].copy_(tensors["best"])
    tensors["moment"].zero_()
    state["comparisons"].append(entry)
    label = f"Refine · {tag} · retained {state['best_tag']}"
    print(label,flush=True)
    _checkpoint(job,state,tensors,label)


def _optimize(graph,job,folder,token_id,steps):
    state,tensors = _restore(job,graph,steps)
    if state["step"] < steps:
        data = _calibration(job,folder,token_id,steps)
        if state["step"] or state["row"] or state.get("probe"):
            quant_resume.progress(phase="Refine",done=state["step"],total=steps)
    validation = -1 if not state["comparisons"] else state["comparisons"][-1]["step"]
    if validation < 0 or (state["step"]%4==0 and validation!=state["step"]):
        _validate(graph,state,tensors,job,folder,token_id)
    while state["step"] < steps:
        _update(graph,state,tensors,data[state["step"]],job)
        if state["step"]%4==0:
            _validate(graph,state,tensors,job,folder,token_id)
    return state,tensors["reserve" if "unaccepted" in state else "best"].cpu()


def refine(source,prior,name,mode):
    from . import nvfp4_modes, quantization as q, qwen4_runtime, qwen4_refine_bundle as bundle
    from .tui_status import in_use

    job = quant_resume.active
    if (not job or mode not in MODES or prior.get("recipe")!=nv.RECIPES[bundle.MODE]
            or prior.get("nvfp4_mode")!=bundle.MODE or prior.get("source")!=source
            or not any(row["folder"]==source and row.get("qwenNvfp4") for row in q.sources())):
        raise ValueError("Select an existing Qwen4 W4A16 bundle and its matching BF16 checkpoint")
    if in_use():
        raise RuntimeError("진행 중인 Trial 작업을 먼저 마쳐 주세요.")
    path, saved = q.resolve_model(prior["id"])
    if prior != saved:
        raise ValueError("W4A16 receipt changed")
    name = q.output_name(name,mode)
    nvfp4_modes.bind_mode(job,bundle.MODE)
    if "identity" not in job.state:
        if name.casefold() == path.stem.casefold():
            name = q.output_name(q.base_name(name)[:105]+"-"+prior["id"][:8],mode)
        name = q.refine_target(name,"NVFP4").stem
    elif job.state["identity"]["name"]!=name:
        # A collision suffix may have been assigned when the job first started.
        name = job.state["identity"]["name"]
    if job.state.get("publish_nvfp4"):
        return bundle.publish(job,path,prior,name,None,None)
    folder = q.ROOT/source
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    qwen4_runtime.activate(folder)
    from .trial_runtime import ensure_torch
    ensure_torch()
    import torch
    from .layer_stream import Checkpoint
    from .quant_portable_capture import StreamingModel
    from .qwen4_refine_weights import Shape, Experts
    from .qwen4_refine_graph import Graph

    store = Checkpoint(folder)
    if store.signature!=prior["signature"]:
        raise ValueError("The BF16 teacher changed after the selected export")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Qwen4 W4A16 반복 품질개선에는 BF16 지원 CUDA GPU가 필요합니다.")
    device = torch.device("cuda:0")
    cfg = json.loads((folder/"config.json").read_bytes())
    shape = Shape.from_config(cfg["text_config"])
    steps = MODES[mode]
    job.state.update(ara_protection=True,refine_steps=steps)
    job.bind(source,"NVFP4",name,store.signature,prior["chat_tokenizer"],job.folder,
             bundle.ALLOCATOR,prior["id"])
    scratch = (1 if steps==8 else 2)*shape.total + (2<<30)
    bundle.prepare(job,path,prior,name,scratch_bytes=max(0,scratch-job.free_slots()),store=store)
    print("HERETIC-REFINE-OUTPUT "+name,flush=True)
    print(f"Refine · W4A16 · {steps} steps · {steps*LENGTH*WINDOWS:,} tokens · "
          "expert-only Local-Hessian + KL · ARA, attention, PLE frozen",flush=True)
    pages = Experts(path.with_suffix(""),shape,job)
    with StreamingModel(folder,store,device) as runtime:
        graph = Graph(runtime,pages,job,prior["ple_scale"])
        state,gains = _optimize(graph,job,path.with_suffix(""),prior["chat_tokenizer"],steps)
    pages.cache.clear()
    chosen = state.get("unaccepted") or dict(tag=state["best_tag"],slot=state["best_slot"],
                                           seals=state["best_seals"],quality=state["best"])
    if chosen["seals"]:
        pages.verify(chosen["slot"],chosen["seals"])
    details = dict(quality_mode=mode,quality=chosen["quality"],refinement=dict(
        previous_id=prior["id"],previous_sha256=prior["sha256"],recipe=bundle.ALLOCATOR,
        retained=state["best_tag"],selected=chosen["tag"],passed="unaccepted" not in state,
        improved=state["best_tag"]!="baseline",steps=steps,
        protect_ara=True,targets="routed expert gate/up/down only",optimizer="Lion",
        learning_rate=LR,calibration=job.state["kl_calibration"],
        local_hessian=dict(windows_per_round=HESSIAN_WINDOWS,block=16,search="E4M3 neighbors + peak/4 + peak/6"),
        comparisons=state["comparisons"],updates=state["updates"]))
    if state["best_tag"]=="baseline":
        print(f"Refine · 개선 기준 미충족 · {chosen['tag']} 후보 별도 저장 · 기존 파일 유지",flush=True)
    quant_resume.progress(phase="Save",done=0,total=1)
    result = bundle.publish(job,path,prior,name,pages.export(chosen["slot"],gains),details)
    quant_resume.progress(phase="Save",done=1,total=1)
    return result
