# SPDX-License-Identifier: AGPL-3.0-or-later
"""Teacher KL on the local HF graph with bounded vocabulary and decoder pages."""
from __future__ import annotations

import gc
import hashlib
import math
import os

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from . import disk_guard, quant_resume
from .project_paths import ROOT
from .quant_block import Packed, lion_step
from .quant_portable_bench import _weights, _prepare, _score
from .quant_portable_capture import calibration_rows, _tokenizer
from .quant_portable_encode import seed_for, moments, aligned
from .quant_portable_eval import _copy, _accept, _write_rows
from .quant_portable_joint import _scale, propose
from .quant_post import PRESETS
from .quant_refine_mix import MODES


def _digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def _gradient_batch(runtime, weights, ids, total):
    """Backpropagate through the checkpointed student once for each bounded batch."""
    with torch.no_grad(), _weights(runtime,None,None):
        teacher = runtime.forward(ids)
        head = runtime.weight(runtime.head)
    with _weights(runtime,weights,weights.lookup):
        hidden = runtime.forward(ids,checkpoint=True)
        with torch.no_grad():
            student = runtime.weight(runtime.head)
        ref = teacher.flatten(0,1)
        x = hidden.detach().flatten(0,1)
        dx = torch.empty_like(x)
        chunk = max(1,min(256,(4<<20)//len(head)))
        loss = 0.
        for off in range(0,len(x),chunk):
            sl = slice(off,off+chunk)
            with torch.no_grad(),_weights(runtime,None,None):
                p = runtime.project(ref[sl],weight=head).float().log_softmax(-1)
            tile = x[sl].detach().requires_grad_(True)
            q = runtime.project(tile,weight=student).float().log_softmax(-1)
            kl = (p.exp()*(p-q).masked_fill(p.isneginf(),0)).sum()/total
            dx[sl], = torch.autograd.grad(kl,tile)
            loss += float(kl.detach())
        if not math.isfinite(loss) or not torch.isfinite(dx).all():
            raise ValueError("Invalid portable KL adjoint")
        del head, student, teacher, ref
        if hidden.requires_grad:
            hidden.backward(dx.reshape_as(hidden))
    return loss


def _save(run,tag,params,moments,step,history,importance):
    previous = run.job.state.get("portable_update") or {}
    idx = 1-int(previous.get("idx",0))
    path = run.job.path(f"scale{idx}.bin")
    disk_guard.check(path)
    save_file({**{"p."+k:v.detach().cpu() for k,v in params.items()},
               **{"m."+k:v.detach().cpu() for k,v in moments.items()}},path)
    with path.open("r+b") as f:
        os.fsync(f.fileno())
    run.job.save(tag,portable_update=dict(tag=tag,idx=idx,sha256=_digest(path),step=step,
                                          losses=history,importance=importance))


def _train(run,tag,weights,windows,start,steps,phase,*,per_matrix=False):
    device = run.graph.device
    keys = [k for group in run.by_layer.values() for k in group]
    if not keys:
        return {},{},[]
    checkpoint = run.job.state.get("portable_update")
    if checkpoint and checkpoint["tag"]==tag:
        saved = run.job.path(f"scale{checkpoint['idx']}.bin")
        if _digest(saved)!=checkpoint["sha256"]:
            raise ValueError("Invalid KL scale checkpoint")
        data = load_file(saved,device="cpu")
        offset,history = checkpoint["step"], checkpoint["losses"]
        params = {k:data["p."+k].to(device).requires_grad_() for k in keys}
        velocity = {k:data["m."+k].to(device) for k in keys}
        importance = checkpoint["importance"]
        del data
    else:
        params = {k:torch.ones(1 if per_matrix else math.prod(run.inventory[k].shape[:-1]),
                              device=device,requires_grad=True) for k in keys}
        velocity = {k:torch.zeros_like(p) for k,p in params.items()}
        importance = dict.fromkeys(keys,0.)
        offset,history = 0,[]
    weights.gains = params
    for step in range(offset,steps):
        values = windows(start+step)
        total = sum(a.numel() for a in values)
        seen = 0
        loss = 0.
        for index,ids in enumerate(values):
            disk_guard.check(run.work)
            loss += _gradient_batch(run.graph,weights,ids,total)
            seen += ids.numel()
            if index%16==0 or seen==total:
                print(f"{phase} · {start+step+1} · {seen:,}/{total:,} · KL {loss*total/seen:.7f}",flush=True)
        active = {k:p for k,p in params.items() if p.grad is not None}
        if not active:
            raise ValueError("No trainable GGUF projection reached the output")
        for k,p in active.items():
            importance[k] += float(p.grad.abs().mean())
        lion_step(active,velocity,.001)
        history.append(dict(step=start+step+1,tokens=seen,kl=loss))
        _save(run,tag,params,velocity,step+1,history,importance)
        quant_resume.progress(phase=phase,done=start+step+1,total=windows.steps)
    weights.gains = {}
    return {k:v.detach().cpu() for k,v in params.items()},importance,history


def _apply_scales(run,weights,params):
    dest = run.candidate()
    _copy(run.incumbent(),dest)
    with dest.open("r+b") as fp:
        for k,v in params.items():
            if (v==1).all():
                continue
            tensor = weights.tensors[k]
            width,size = run.gguf.GGML_QUANT_SIZES[tensor.tensor_type]
            cols = int(tensor.shape[0])
            blocks = tensor.data.reshape(-1,cols//width,size)
            fp.seek(int(tensor.data_offset))
            for start in range(0,len(blocks),1024):
                tile = blocks[start:start+1024]
                gain = v[start:start+len(tile),None].expand(-1,tile.shape[1])
                base = Packed(tile,tensor.tensor_type,(len(tile),cols),width)
                _scale(base,gain).data.tofile(fp)
        fp.flush()
        os.fsync(fp.fileno())


def _holdout(run):
    sets = getattr(run.job,"benchmark",None)
    if sets is None:
        vocab = run.graph.store.entries[run.graph.head].shape[0]
        sets = _prepare(run.folder,run.token_id,vocab,run.job)
    rows = sets[0]["SELECTION"]
    by_group = {}
    for doc in rows:
        label = doc["label"]
        if label not in by_group or (label=="long" and len(doc["ids"])>len(by_group[label])):
            by_group[label] = doc["ids"]
    return [torch.tensor([v[:-1]],dtype=torch.long) for v in by_group.values()]


@torch.no_grad()
def _check(run,weights,sets):
    """Paired probes use no reporting documents and never train the teacher."""
    runtime = run.graph
    vocab = runtime.store.entries[runtime.head].shape[0]
    scores = []
    for ids in sets:
        with _weights(runtime,None,None):
            teacher = runtime.forward(ids)[0]
        with _weights(runtime,weights,weights.lookup):
            estimate = runtime.forward(ids)[0]
        kl,hits,_ = _score(runtime,teacher,estimate,weights,weights.lookup,vocab)
        scores.append((kl,hits))
    def metric(start):
        tail = [(a[start:],b[start:]) for a,b in scores if len(a)>start]
        if not tail:
            raise ValueError("No long-context verification positions")
        kl = torch.cat([a for a,b in tail])
        hits = int(sum(b.sum() for a,b in tail))
        return dict(kl=float(kl.double().mean()),positions=len(kl),hits=hits,
                    top1=100*hits/len(kl),sequences=len(tail))
    return dict(metric(0),long_context_8192_plus=metric(8191))


def _joint(run,mode,tag,iteration):
    from .quant_block_guard import accepts
    if tag in run.state["done"] or not run.by_layer:
        return
    layers = sorted(run.by_layer)
    if mode=="balanced":
        scores = run.state["quality"]["layers"]
        chosen = sorted((r for r in scores if r["layer"] in layers),
                        key=lambda r:-r["selection_hidden_state_nmse"])[:6]
        layers = sorted(r["layer"] for r in chosen)
    target = run.candidate()
    phase = "Joint" if tag=="joint" else ("Refine" if mode in MODES else "Scale")
    saved = run.job.state.get("joint_portable") or {}
    if saved.get("tag")!=tag:
        _copy(run.incumbent(),target)
        saved = dict(tag=tag,done=[],changes=0)
        run.job.save(tag,joint_portable=saved)
    sets = _holdout(run)
    # Restore a layer interrupted during the write, before rescoring it.
    if "pending" in saved:
        source = run.weights(run.incumbent())
        with target.open("r+b") as fp:
            for k in saved.pop("pending"):
                t = source.tensors[k]
                fp.seek(int(t.data_offset))
                t.data.tofile(fp)
            fp.flush()
            os.fsync(fp.fileno())
        del source
    weights = run.weights(target)
    baseline = _check(run,weights,sets)
    for j,layer in enumerate(layers):
        if layer in saved["done"]:
            continue
        pending = {}
        for k in run.by_layer[layer]:
            disk_guard.check(target)
            info = run.inventory[k]
            inputs,source = moments(run.names.get(k,()),run.paths,info.shape[-1],seed_for(k))
            if source!="activations":
                continue
            inputs,source = aligned(run.model,k,inputs,seed_for(k))
            if source!="activations":
                continue
            updates,_ = propose(run.model,k,info,weights.tensors[k],inputs,mode,iteration,run.graph.device)
            if updates:
                pending[k] = updates
        accepted = False
        if pending:
            saved["pending"] = list(pending)
            run.job.save(tag,joint_portable=saved)
            with target.open("r+b") as fp:
                for k,updates in pending.items():
                    _write_rows(fp,weights.tensors[k],updates)
                fp.flush()
                os.fsync(fp.fileno())
            del weights
            weights = run.weights(target)
            candidate = _check(run,weights,sets)
            accepted = accepts(baseline,candidate)
            if accepted:
                baseline = candidate
                saved["changes"] += sum(map(len,pending.values()))
            else:
                source = run.weights(run.incumbent())
                with target.open("r+b") as fp:
                    for k in pending:
                        t = source.tensors[k]
                        fp.seek(int(t.data_offset))
                        t.data.tofile(fp)
                    fp.flush()
                    os.fsync(fp.fileno())
                del weights,source
                weights = run.weights(target)
            del saved["pending"]
        saved["done"].append(layer)
        run.job.save(tag,joint_portable=saved)
        quant_resume.progress(phase=phase,done=j+1,total=len(layers))
        print(f"{tag} · layer {layer} · {'keep update' if accepted else 'keep parent'}",flush=True)
    del weights
    report = run.score(target,tag) if saved["changes"] else run.state["quality"]
    run.commit(tag,report,bool(saved["changes"] and _accept(run.state["quality"],report)),
               guarded_rows=saved["changes"])


class Windows:
    def __init__(self,data,steps,tokens,device):
        self.data,self.steps,self.tokens = data,steps,tokens
        self.batch = 2 if device.type=="cuda" else 1

    def __call__(self,step):
        n = (self.tokens+1023)//1024
        start,stop = n*step//self.steps,n*(step+1)//self.steps
        result = []
        for i in range(start,stop,self.batch):
            count = min(self.batch,stop-i)
            rows = (torch.as_tensor(self.data.read_batch(i,count)[0]).long()
                    if hasattr(self.data,"read_batch") else self.data[i:i+count])
            if i+count==n and self.tokens%1024:
                if count>1:
                    result.append(rows[:-1])
                rows = rows[-1:,:self.tokens%1024]
            result.append(rows)
        return result


def _calibration(run,mode,percent,steps):
    from .quant_plus import Budget
    from .quant_plus_unique import prepare_unique
    from .quant_plus_mix import collect_mix
    train,_ = calibration_rows(run.work)
    cache = ROOT/"cache"/"gsq-plus"
    directory = _tokenizer(run.folder,run.work)
    key = hashlib.sha256((run.token_id+_digest(directory/"tokenizer.json")).encode()).hexdigest()
    if mode=="high_plus":
        budget = Budget(percent)
        data = prepare_unique(directory,cache,key,budget,run.job,raw_only=True)
        return Windows(data,steps,budget.tokens,run.graph.device)
    if mode in MODES:
        n = steps*500
        ids = collect_mix(directory,cache,key,n,"Refine",unique_refine=True)[0]
        if ids.shape!=(n,1024) or len({hashlib.sha256(row).digest() for row in ids})!=n:
            raise ValueError("Incomplete unique refinement calibration")
        train = torch.from_numpy(ids).long()
    elif mode=="balanced":
        train = train[:2000]
    return Windows(train,steps,train.numel(),run.graph.device)


def corrections(run,mode,percent):
    if not run.by_layer:
        raise ValueError("The graph does not expose any adjustable decoder projection")
    if mode in ("high","high_plus"):
        from .quant_portable_swaps import reassign
        if "importance" not in run.state:
            base = calibration_rows(run.work)[0]
            windows = Windows(base,32,base.numel(),run.graph.device)
            w = run.weights(run.incumbent())
            _,importance,history = _train(run,"output-kl",w,windows,0,32,"Kl",per_matrix=True)
            del w
            run.state["importance"]=importance
            run.state["history"].append(dict(tag="output-kl",training=history))
            run.job.save("output-kl",portable_stages=run.state,portable_update=None)
        reassign(run,run.state["importance"])
    if mode not in MODES:
        _joint(run,mode,"joint",0)
    steps = MODES[PRESETS.get(mode,mode)]
    windows = _calibration(run,mode,percent,steps)
    phase = "Refine" if mode in MODES else "Scale"
    for start in range(0,steps,4):
        tag = f"{phase}-{start+4}"
        if tag in run.state["done"]:
            continue
        if start%8==4:
            _joint(run,mode,tag+"-codes",start)
        w = run.weights(run.incumbent())
        params,_,history = _train(run,tag,w,windows,start,4,phase)
        _apply_scales(run,w,params)
        del w,params
        gc.collect()
        quality = run.score(run.candidate(),tag)
        run.commit(tag,quality,_accept(run.state["quality"],quality),training=history)
