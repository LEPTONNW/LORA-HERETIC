# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only, layer-streamed first-prediction diagnostics. No evaluation-set access."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
import sys
from uuid import uuid4

from .project_paths import CHECKPOINTS, ROOT, active_journal


def cosine(x, y):
    scale = x.norm()*y.norm()
    return float(x.dot(y)/scale) if scale > 1e-12 else None


def median(rows):
    """Geometric median via smoothed Weiszfeld iterations."""
    x = rows.mean(0)
    for _ in range(64):
        weights = (rows-x).norm(dim=1).clamp_min(1e-8).reciprocal()
        nxt = (weights @ rows)/weights.sum()
        if (nxt-x).norm() <= 1e-6 * (1 + x.norm()):
            return nxt
        x = nxt
    return x


def geometry(rows):
    import torch
    x = rows.double()
    n = len(x)//2
    if n < 2 or len(x) != 2*n or not torch.isfinite(x).all():
        raise ValueError("Invalid paired residuals")
    a,b = x.chunk(2)
    ma,mb = a.mean(0),b.mean(0)
    ga,gb = median(a),median(b)
    delta = mb-ma
    distances = torch.cdist(x,x).fill_diagonal_(0)
    within = torch.cat([distances[:n,:n],distances[n:,n:]]).sum(1)/(n-1)
    other = torch.cat([distances[:n,n:],distances[n:,:n]]).mean(1)
    sil = (other-within)/torch.maximum(other,within).clamp_min(1e-12)
    # Small dual PCA (2n × 2n). Publish only 2-D group counts, no input text or raw states.
    centered = x-x.mean(0)
    vals,vecs = torch.linalg.eigh(centered @ centered.T)
    vals = vals.clamp_min(0)
    xy = vecs[:,[-1,-2]] * vals[[-1,-2]].sqrt()
    spread = xy.abs().amax(0).clamp_min(1e-10)
    ij = ((xy/spread+1)*torch.tensor([15.5,3.5])).round().long()
    counts = [torch.bincount(part,minlength=256).tolist() for part in (ij[:,0]+32*ij[:,1]).chunk(2)]
    return dict(cos=cosine(ma,mb), norm_a=ma.norm().item(), norm_b=mb.norm().item(),
                delta=delta.norm().item(), median_cos=cosine(ga,gb), median_delta=(gb-ga).norm().item(),
                silhouette=sil.mean().item(), variance=(vals[-2:].sum()/vals.sum().clamp_min(1e-12)).item(),
                pca=counts),delta


def summarize(diag, pairs, tags, n, streams, experts):
    import torch
    hidden = torch.cat(diag["hidden"]).float()
    if len(hidden) != len(tags)*2*n:
        raise ValueError("Incomplete residual capture")
    if streams > 1:
        hidden = hidden.reshape(len(hidden),streams,-1).mean(1)
    routes = torch.cat(diag["routes"]) if experts else None
    if routes is not None and (len(routes)!=len(hidden) or routes.min()<0 or routes.max()>=experts):
        raise ValueError("Invalid expert count")
    part, directions = {}, {}
    for i,name in enumerate(tags):
        take=slice(i*n*2,(i+1)*n*2)
        metrics,directions[name] = geometry(hidden[take])
        for group,field in (("attn.o_proj","attn"),("mlp.down_proj","mlp")):
            metrics[field] = float(pairs[group][0][1][take].float().norm(dim=-1).mean())
        if routes is not None:
            metrics["experts"] = [torch.bincount(x.flatten(),minlength=experts).tolist()
                                  for x in routes[take].chunk(2)]
        part[name]=metrics
    comparisons={a+" / "+b:cosine(directions[a],directions[b])
                 for i,a in enumerate(tags) for b in tags[i+1:]}
    return dict(groups=part, comparisons=comparisons)


def inputs(model, paired):
    from .oathburn_recipe import calibration
    from .utils import batchify
    if paired:
        path=ROOT/"resources"/"residual-pairs.json"
        if not path.is_file() or path.resolve()!=path or path.stat().st_size>2**20:
            raise ValueError("Check resources/residual-pairs.json")
        sets=json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(sets,dict) or set(sets)!={"ko","en"}:
            raise ValueError("Expected ko + en")
        n=len(sets["en"]["a"])
        if not 2<=n<=64 or any(not isinstance(g,dict) or set(g)!={"a","b"} or any(
                not isinstance(v,list) or len(v)!=n or any(not isinstance(s,str) or not s.strip()
                or len(s)>2048 for s in v) for v in g.values()) for g in sets.values()):
            raise ValueError("Expected 2–64 matched strings in each A/B group")
        raw={lang:sets[lang]["a"]+sets[lang]["b"] for lang in ("ko","en")}
    else:
        n=32
        raw={"ARA":[p.user for p in calibration(n)]}
    tags,batches=[],[]
    for lang,questions in raw.items():
        for thinking in ((False,True) if model.qwen4_stream else (None,)):
            label = lang + ("" if thinking is None else " ON" if thinking else " OFF")
            tags.append(label)
            for subset in batchify(questions,model.settings.batch_size):
                chats=[[dict(role="user",content=s)] for s in subset]
                tok = model.tokenizer
                if thinking is not None:
                    ids=tok.apply_chat_template(chats,tokenize=True,add_generation_prompt=True,
                                                enable_thinking=thinking)
                    batch=tok.pad([{"input_ids":row} for row in ids],padding=True,return_tensors="pt")
                else:
                    texts=[tok.apply_chat_template(c,tokenize=False,add_generation_prompt=True) for c in chats]
                    batch=tok(texts,add_special_tokens=False,padding=True,return_tensors="pt")
                if batch["input_ids"].shape[-1]>4096 or not batch["attention_mask"][:,-1].all():
                    raise ValueError("Check token length or left padding")
                batches.append(batch)
    return tags,n,batches


def scan(model,directory,paired,emit):
    import torch
    from .disk_guard import check
    from .layer_capture import _capture,_embed,_HiddenStates
    stream=model.layer_stream
    tags,n,batches=inputs(model,paired)
    cfg=stream.text.config
    rows=[]
    with torch.no_grad(), ExitStack() as stack:
        states=_HiddenStates(1024*2**20,directory,stack,stream.cache)
        with stream.embedding.active():
            for i,batch in enumerate(batches):
                states.put(i,_embed(stream,batch["input_ids"].to(stream.device)))
        for i,layer in enumerate(stream.layers):
            check(directory)
            stream.cache.check_host_pressure()
            diag=dict(routes=[],hidden=[])
            with layer.active():
                pairs=_capture(model,i,batches,states,True,diagnostics=diag)
            stats=summarize(diag,pairs,tags,n,cfg.hc_count if stream.qwen4 else 1,
                            cfg.num_experts if stream.qwen4 else 0)
            row=dict(layer=i,attention=cfg.layer_types[i],**stats)
            rows.append(row)
            emit("layer",row=row,total=len(stream.layers),samples=n)
            del pairs,diag
    return dict(rows=rows,samples=n,position="last prompt token",projection="PCA",
                streams=getattr(cfg,"hc_count",1),pairs=paired)


def emit(event,**payload):
    print(json.dumps(dict(event=event,**payload),allow_nan=False),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",required=True)
    parser.add_argument("--pairs",action="store_true")
    args=parser.parse_args()
    folder=ROOT/args.source
    if folder.resolve()!=folder or not folder.is_dir():
        raise ValueError("Invalid analysis source")
    from .qwen4_runtime import activate
    activate(folder)
    from .quantization import sources
    if not any(x["folder"]==args.source and (x.get("qwenNvfp4") or not x.get("portable"))
               for x in sources()):
        raise ValueError("Select a local BF16 checkpoint")
    from .study_lock import acquire_marker
    from .disk_guard import watch
    from .oathburn_recipe import local_settings
    from .bundled_evaluation import offline_model_loading
    from .model import Model
    import torch

    directory=CHECKPOINTS/"analysis"
    if directory.resolve()!=directory:
        raise ValueError("Invalid analysis path")
    directory.mkdir(exist_ok=True,parents=True)
    journal=active_journal()
    journal.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    with ExitStack() as stack:
        stack.callback(os.close,acquire_marker(journal))
        stack.enter_context(offline_model_loading())
        stack.enter_context(watch(lambda drive: emit("error",message=f"{drive} · disk full")))
        settings=local_settings(folder,directory)
        settings.batch_size=4
        settings.response_prefix=None
        model=Model(settings)
        report=scan(model,directory,args.pairs,emit)
        report.update(source=args.source,signature=model.layer_stream.store.signature,
                      created=datetime.now(timezone.utc).isoformat(),schema=1)
        name=directory/f"residual-{uuid4().hex}.json"
        tmp=name.with_suffix(".partial")
        with tmp.open("x",encoding="utf-8") as f:
            json.dump(report,f,ensure_ascii=False,allow_nan=False)
        tmp.rename(name)
        emit("done",file=name.relative_to(ROOT).as_posix())


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        emit("error",message=f"{type(exc).__name__}: {exc}")
        sys.exit(1)
