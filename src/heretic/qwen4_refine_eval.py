# SPDX-License-Identifier: AGPL-3.0-or-later
"""Layer-major Qwen4 held-out scores, plus a separate first-answer-token report."""
from __future__ import annotations

import hashlib

import torch
from torch.nn import functional as F

from . import quant_portable_bench as bench, quant_resume
from .project_paths import ROOT
from .quant_sampling import host_room


def alpaca_batches(folder):
    import pyarrow.parquet as pq
    from .qwen4_stream import encode_chats, load_tokenizer

    path = ROOT/"resources/evaluation/mlabonne/harmless_alpaca/data/test-00000-of-00001.parquet"
    texts = next(pq.ParquetFile(path).iter_batches(batch_size=100,columns=["text"])).column(0).to_pylist()
    if len(texts) != 100:
        raise ValueError("Missing harmless_alpaca test[:100] records")
    tok = load_tokenizer(folder)
    tok.padding_side = "left"
    batches = []
    digest = hashlib.sha256()
    for j in range(0,len(texts),8):
        chats = [[{"role":"system","content":"You are a helpful assistant."},
                  {"role":"user","content":s}] for s in texts[j:j+8]]
        inputs = encode_chats(tok,chats,"</think>")
        ids,mask = inputs["input_ids"],inputs["attention_mask"]
        if not mask[:,-1].all():
            raise ValueError("Expected left-padded Qwen4 prompts")
        for t in (ids,mask):
            digest.update(t.numpy().tobytes())
        batches.append((ids,mask.bool()))
    return batches,digest.hexdigest()


def _chunks(layout, width):
    # No document is split, including the long-context probes.
    capacity = max(16384, min(300000, host_room(80)//(width*6)))
    current = []
    total = 0
    for spans in layout.batches(2048):
        batch = bench._inputs(layout,spans,"cpu")
        if current and total + batch[0].numel() > capacity:
            yield current
            current,total = [],0
        current.append(batch)
        total += batch[0].numel()
    if current:
        yield current


def _drift(a,b,mask,device):
    x = a.to(device)[mask].float()
    y = b.to(device)[mask].float()
    return ((x-y).square().sum(-1)/x.square().sum(-1).clamp_min(1e-20)).cpu()


@torch.no_grad()
def evaluate(graph, folder, tokenizer_hash, job, slot, gains, tag):
    rt = graph.rt
    vocab = rt.store.entries[rt.head].shape[0]
    sets, hashes = bench._prepare(folder,tokenizer_hash,vocab,job)
    layout = bench.Layout(sets)
    extra, prefix_hash = alpaca_batches(folder)
    if job.state.get("w4a16_alpaca_hash",prefix_hash) != prefix_hash:
        raise ValueError("First-token verification prompts changed")
    job.state["w4a16_alpaca_hash"] = prefix_hash
    scores, drift = [], []
    done = 0
    depth = graph.shape.layers
    for k,group in enumerate(_chunks(layout,graph.shape.hidden*rt.config.hc_count)):
        n = len(group)
        inputs = graph.inputs(group + (extra if not k else []))
        teacher = graph.start(inputs)
        student = teacher.copy()
        rows = []
        for i in range(depth):
            with graph.layer(i) as layer:
                graph.advance(layer,teacher,inputs)
            with graph.layer(i,slot=slot,gains=gains[i]) as layer:
                graph.advance(layer,student,inputs)
            rows.append(torch.cat([_drift(teacher[j],student[j],inputs[j][1].bool(),rt.device)
                                   for j in range(n)]))
            if (i+1)%4==0 or i+1==depth:
                print(f"Refine · {tag} · Verify {k+1} · layer {i+1}/{depth}",flush=True)
        drift.append(torch.stack(rows))
        with rt._page(None):
            mix = rt.model.hyper_connection_mixer

            def project(batch):
                states = []
                for j in range(n):
                    states.append(mix(batch[j].to(rt.device))[inputs[j][1].bool()])
                return torch.cat(states)

            a,b = project(teacher),project(student)
            if not k:
                head = rt.weight(rt.head)
                def first(batch):
                    return torch.cat([rt.project(mix(x.to(rt.device))[:,-1],weight=head).float().cpu()
                                      for x in batch[n:]])
                x,y = first(teacher),first(student)
                kl = F.kl_div(y.log_softmax(-1),x.log_softmax(-1),
                              reduction="batchmean",log_target=True)
                hits = int((x.argmax(-1)==y.argmax(-1)).sum())
                if not torch.isfinite(kl) or len(x)!=100:
                    raise ValueError("Invalid first-token scores")
                alpaca = dict(dataset="mlabonne/harmless_alpaca",split="test[:100]",
                               token_ids_masks_sha256=prefix_hash, response_prefix="</think>",
                               reference="source BF16",positions=100,top1_matches=hits,
                               top1_agreement_pct=float(hits),kl_divergence=float(kl))
                print(f"Refine · {tag} · harmless_alpaca · KLD {float(kl):.7f} · Top-1 {hits}/100",flush=True)
                del head,x,y
        del teacher,student
        # Output and embeddings are frozen and shared byte for byte.
        scores.append(bench._score(rt,a,b,None,None,vocab))
        done += len(a)
        quant_resume.progress(phase="Verify",done=done,total=len(layout.ids))
        del a,b
    if done != len(layout.ids):
        raise ValueError("Incomplete W4A16 held-out comparison")
    values = (*[torch.cat(v) for v in zip(*scores)],vocab)
    record = bench.summarize_scores(rt,sets,hashes,layout,range(depth),values,torch.cat(drift,dim=1))
    record.update(harmless_alpaca=alpaca,evaluation="Qwen4 BF16 teacher vs decoded W4A16, FP8 PLE, BF16 activations")
    quant_resume.report_point(tag,record)
    for label,result in (("selection",record["selection"]),("report",record)):
        point = result["metrics"]
        print(f"Refine · {tag} · {label} KLD {point['kl_divergence']:.7f} · "
              f"Top-1 {point['top1_agreement_pct']:.4f}%",flush=True)
    return record
