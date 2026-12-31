# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate the actual packed candidate and update only private, resumable slots."""
from __future__ import annotations

from collections import defaultdict
import json
import os
import re

import numpy as np
import torch

from . import disk_guard, quant_resume
from . import quant_portable_encode as codec, quant_portable_gguf as layout
from .quant_portable_capture import StreamingModel, GraphUnavailable
from .quant_portable_graph import Weights, routes
from .quant_block import SCALES
from .quant_block_guard import selection_passes
from .quant_refine_mix import MODES
from .quant_portable_bench import evaluate

LEARNABLE = set(SCALES) | {"Q3_K","Q5_K"}

LAYER = re.compile(r"(?:^|\.)(?:blk|layers|blocks|h)\.(\d+)\.")


def _layer(key):
    found = LAYER.search(key)
    return int(found.group(1)) if found else -1


def _frozen(folder, names, enabled):
    if not enabled:
        return set()
    path = folder/"layerwise-ara.json"
    if not path.is_file():
        raise ValueError("Missing layerwise-ara.json for protected refinement")
    plan = json.loads(path.read_bytes())["plan"]
    if plan.get("kind") == "external_lora":
        # Explicit edits include the embedding and PLE, which are not ARA slots.
        edited = set(plan["edited_tensors"])
        protected = {key for key, src in names.items() if edited.intersection([key, *src])}
        if not protected or edited.difference(t for k in protected for t in [k, *names[k]]):
            raise ValueError("Unable to match all imported LoRA targets for protection")
        return protected
    layers = plan["layers"]
    outputs = {"attn":("o_proj","out_proj","attn_output","ssm_out"),
               "mlp":("down_proj","ffn_down")}
    protected = set()
    for i,layer in enumerate(layers):
        if not layer["slot"]:
            continue
        mode = layer.get("mode","both")
        for tag,roles in outputs.items():
            if mode not in (tag,"both"):
                continue
            matched = {k for k,src in names.items()
                       if any(_layer(t)==i and any(role in t for role in roles) for t in [k,*src])}
            if not matched:
                raise ValueError(f"Unable to match ARA {i}/{tag}")
            protected.update(matched)
    if not protected:
        raise ValueError("Empty ARA protection set")
    return protected


def _copy(source, dest):
    if source==dest:
        return
    if source.resolve()!=source or dest.resolve()!=dest:
        raise ValueError("Unsafe stage path")
    disk_guard.check(dest)
    if dest.exists() and dest.stat().st_nlink!=1:
        raise ValueError("Unsafe scratch slot")
    with source.open("rb") as src, dest.open("wb") as f:
        while chunk:=src.read(16<<20):
            disk_guard.check(dest)
            f.write(chunk)
        f.flush()
        os.fsync(f.fileno())


def _compact(report):
    if report is None:
        return None
    return {k:report[k] for k in ("metrics","long_context_8192_plus","token_ids_sha256","sequences")}


def _accept(parent, proposal):
    old, new = parent["selection"],proposal["selection"]
    return selection_passes(old,new)


def _weights_only(model, inventory, plan, names, paths, tmp, job, mode, protected):
    """Row-only optimization for checkpoints without an executable text graph."""
    from .quant_portable_joint import propose
    from .quant_post import PRESETS
    if mode=="fast":
        return []
    phase = "Refine" if mode in MODES else "Joint"
    steps = MODES[PRESETS.get(mode,mode)]
    keys = [k for k,v in plan.items() if v in LEARNABLE and k not in protected]
    scratch = job.path("a.part")
    start = job.state.get("row_only",0)
    if not start:
        _copy(tmp,scratch)
    reader = layout.converter()[0].GGUFReader(str(tmp if start<len(keys) else scratch))
    tensors = {t.name:t for t in reader.tensors}
    rows = job.state.get("row_count",0)
    with scratch.open("r+b") as fp:
        for i in range(start,len(keys)):
            k=keys[i]
            info = inventory[k]
            inputs,origin=codec.moments(names.get(k,()),paths,info.shape[-1],codec.seed_for(k))
            if origin=="activations":
                inputs,_=codec.aligned(model,k,inputs,codec.seed_for(k))
            updates,details = propose(model,k,info,tensors[k],inputs,mode,0,
                                      torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
                                      scale_steps=steps)
            if updates:
                _write_rows(fp,tensors[k],updates)
                rows+=len(updates)
            fp.flush()
            os.fsync(fp.fileno())
            job.save(phase,row_only=i+1,row_count=rows)
            quant_resume.progress(phase=phase,done=i+1,total=len(keys))
    del tensors,reader
    job.save(phase,row_output_ready=True)
    _copy(scratch,tmp)
    return [dict(stage=phase,objective="row reconstruction",matrices=len(keys),
                 scale_steps=steps,accepted_rows=rows)]


def _write_rows(fp, tensor, updates):
    cols = int(tensor.shape[0])
    n = int(tensor.n_elements)//cols
    stride = int(tensor.n_bytes)//n
    for i,row in sorted(updates.items()):
        if not 0<=i<n or row.nbytes!=stride or row.dtype!=np.uint8:
            raise ValueError(f"Invalid GGML row edit in {tensor.name}")
        fp.seek(int(tensor.data_offset)+i*stride)
        fp.write(row.tobytes())


def optimize(folder,store,model,inventory,names,paths,work,tmp,plan,job,cal,mode,percent,protect_ara,token_id,prior):
    protected = _frozen(folder,names,protect_ara)
    graph = None
    reason = None
    try:
        links = routes(model,store,names,inventory,plan)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        graph = StreamingModel(folder,store,device)
        if not graph.head:
            raise GraphUnavailable("No text output projection")
        if not cal["available"] and mode!="fast":
            raise GraphUnavailable(cal.get("reason","No calibration"))
        if not any((folder/file).is_file() for file in ("tokenizer.json","tokenizer-compat/tokenizer.json",
                                                       "tokenizer.model","spiece.model","tekken.json")):
            raise GraphUnavailable("No tokenizer files")
    except (ImportError,ValueError,KeyError,AttributeError,NotImplementedError) as exc:
        reason = str(exc)
    if reason is not None:
        reason = reason.splitlines()[0][:300] if reason else "Untyped graph error"
        if graph is not None:
            graph.close()
        print(f"GGUF · weight reconstruction only · KL/Top-1 unavailable · {reason}",flush=True)
        history = _weights_only(model,inventory,plan,names,paths,tmp,job,mode,protected)
        return None,dict(objective="weights",reason=reason,stages=history,protected=sorted(protected))
    with graph:
        run = Run(folder,graph,model,inventory,names,paths,work,tmp,plan,links,job,token_id,protected)
        return run.optimize(mode,percent,prior)


class Run:
    def __init__(self,folder,graph,model,inventory,names,paths,work,tmp,plan,links,job,token_id,protected):
        self.folder,self.graph,self.model,self.inventory = folder,graph,model,inventory
        self.names,self.paths,self.work,self.tmp = names,paths,work,tmp
        self.plan,self.links,self.job,self.token_id = plan,links,job,token_id
        self.protected = protected
        self.gguf = layout.converter()[0]
        self.state = job.state.get("portable_stages",dict(slot="publish.part",history=[],done=[]))
        if "plan" in self.state:
            plan.update(self.state["plan"])
        self.keys = [k for k,v in plan.items() if v in LEARNABLE and k not in protected
                     and k!="per_layer_token_embd.weight" and k in names]
        self.by_layer = defaultdict(list)
        for k in self.keys:
            idx = _layer(k)
            if idx<0:
                idx = _layer(self.names[k][0])
            if 0<=idx<len(graph.blocks):
                self.by_layer[idx].append(k)
        if self.state["slot"] not in ("publish.part","a.part"):
            raise ValueError("Invalid incumbent slot")

    def weights(self, path):
        return Weights(self.gguf,path,self.links,self.plan)

    def incumbent(self):
        return self.job.path(self.state["slot"])

    def candidate(self):
        return self.job.path("a.part" if self.incumbent()==self.tmp else "publish.part")

    def score(self,path,tag,plan=None):
        w = Weights(self.gguf,path,self.links,plan or self.plan)
        report = evaluate(self.folder,self.token_id,self.graph,w,w.lookup,self.job)
        quant_resume.report_point(tag,report)
        m = report["selection"]["metrics"]
        print(f"GGUF · {tag} · selection KL {m['kl_divergence']:.7f} · Top-1 {m['top1_agreement_pct']:.3f}%",flush=True)
        return report

    def commit(self,tag,report,accepted,plan=None,**data):
        if accepted:
            if "quality" in self.state:
                self.state["slot"]=self.candidate().name
            if plan:
                self.plan.update(plan)
                self.state["plan"]=dict(self.plan)
            self.state["quality"]=report
        self.state["done"].append(tag)
        self.state["history"].append(dict(tag=tag,accepted=accepted,selection=_compact(report["selection"]),
                                          report=_compact(report),**data))
        self.job.save(tag,portable_stages=self.state,portable_update=None)

    def optimize(self,mode,percent,prior):
        if "quality" not in self.state:
            self.commit("parent" if mode in MODES else "encoded",self.score(self.tmp,"baseline"),True)
        if mode!="fast":
            from .quant_portable_train import corrections
            corrections(self,mode,percent)
        _copy(self.incumbent(),self.tmp)
        return self.state["quality"],dict(objective="full-vocabulary KL",stages=self.state["history"],
                                         protected=sorted(self.protected))
