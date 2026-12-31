# SPDX-License-Identifier: AGPL-3.0-or-later
"""Step-local validation on a separate fixed set, using the exact GGML scale fields."""
from __future__ import annotations

import copy
import math
from collections import Counter

import torch

from . import quant_bench as bench
from .quant_refine_data import _digest, GUARD
from .quant_sampling import device_room, GIB


class _Scaled:
    """Use the same packing as _apply without writing a trial-sized temporary GGUF."""
    def __init__(self, reader, device, gains):
        import dense31 as d
        self.base = copy.copy(reader)
        self.base.device = device
        self.store = reader.store
        self.gains = {d.paths(i)[local]: p for i,layer in gains.items() for local,p in layer.items()}

    def pair(self,key,layer,*,rows=None,measure=False):
        packed = None
        if key in self.gains:
            from .quant_block import Packed
            import dense31 as d
            tensor = self.base.tensors[self.base.names[key]]
            block = Packed.from_tensor(tensor,d.hdr[key]["shape"],d.gguf.GGML_QUANT_SIZES)
            packed = block.scaled(self.gains[key]).data
        return self.base.pair(key,layer,rows=rows,measure=False,packed=packed)

    def begin(self):
        pass

    def end(self,layer):
        pass


def validate(job):
    expected = job.state["kl_calibration"]["guard"]
    rows = job.refine_guard
    totals = Counter()
    for row in rows:
        totals[row["label"]] += len(row["ids"])
    if (totals != expected["group_tokens"] or sum(totals.values()) != GUARD or
            _digest(rows) != expected["sha256"]):
        raise ValueError("Fixed validation set changed")
    official = {tuple(r["ids"]) for items in job.benchmark[0].values() for r in items}
    if any(tuple(r["ids"]) in official for r in rows):
        raise ValueError("Validation and benchmark prompts overlap")


@torch.inference_mode()
def _measure(job, reader, gains, label, safe, device):
    import dense31 as d
    from capture_dense31 import Gemma4TextConfig
    config = Gemma4TextConfig(**d.json.loads((d.cfg/"config.json").read_bytes())["text_config"])
    config._attn_implementation = "sdpa"
    layout = bench.Layout(dict(SELECTION=job.refine_guard,REPORT=[]))
    w = _Scaled(reader,device,gains)
    w.base.safe = safe
    head = d.pre+"embed_tokens.weight"
    with bench._storage(job,len(layout.ids),config.hidden_size,device,d.bf,safe) as states:
        bench._embed(w,states,layout.ids,head,device)
        bench._layer_scores(w,d,config,states,layout,device,label,safe,guard=True)
        kl,matches,_,_ = bench._head(w,states,head,config.final_logit_softcapping,device,
                                    vt=4096 if safe else 8192,pt=512 if safe else 2048)
    if len(kl)!=GUARD-len(job.refine_guard) or not torch.isfinite(kl).all():
        raise ValueError("Incomplete refinement validation")
    return dict(kl=kl.mean().item(),top1=100*int(matches.sum())/len(kl),positions=len(kl),
                by_group={k:kl[layout.tags==i].mean().item() for i,k in enumerate(bench.data.QUOTAS)})


def measure(job,reader,gains,label):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    safe = device.type=="cuda" and device_room(device)<7*GIB
    print(f"Refine · fixed validation · {label} · {GUARD:,} tokens",flush=True)
    try:
        return _measure(job,reader,gains,label,safe,device)
    except torch.cuda.OutOfMemoryError:
        if safe:
            raise
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return _measure(job,reader,gains,label,True,device)


def baseline(job,path,digest,*,label="baseline"):
    from .quant_report import _Weights
    scores = job.state.get("refine_guard_scores",{})
    if digest not in scores:
        value = measure(job,_Weights(path,torch.device("cpu")),{},label)
        job.save(refine_guard_scores={**scores,digest:value})
    return job.state["refine_guard_scores"][digest]


def decision(before,proposal,label):
    if before["positions"]!=proposal["positions"] or not all(
            math.isfinite(score["kl"]) and score["kl"]>=0 for score in (before,proposal)):
        raise ValueError("Mismatched fixed validation scores")
    keep = proposal["kl"]<=before["kl"]
    print(f"Refine · {label} · 고정 검증 KL {before['kl']:.7f} → {proposal['kl']:.7f} · "
          f"Top-1 {proposal['top1']:.2f}% · {'채택' if keep else '이전 상태 복원'}",flush=True)
    return dict(before=before,proposal=proposal,accepted=keep,retained=proposal if keep else before)
