# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bounded GGML encoding with per-projection calibration and held-out row guards."""
from __future__ import annotations

import hashlib
import math
import os
import sys

import numpy as np
import torch

from . import disk_guard, quant_resume, quantization as q
from . import quant_portable_gguf as layout


def setup(folder, store, work):
    if str(q.TOOLS) not in sys.path:
        sys.path.insert(0, str(q.TOOLS))
    os.environ.update(HERETIC_GSQ_INPUT=str(folder), HERETIC_GSQ_WORK=str(work),
                      HERETIC_GSQ_SIGNATURE=store.signature, HERETIC_GSQ_WIDE="1",
                      HERETIC_GSQ_FAST_COMPARE="1", HERETIC_GSQ_ALIGNED="1",
                      HERETIC_GSQ_ADAPTIVE="1", HERETIC_GSQ_UNIFIED=q.UNIFIED)
    from .qwen4_gguf import converter
    converter()
    import dense31
    # A worker normally handles just one run. Do not reuse another job's CUDA cache.
    dense31.work = work
    if "nv31" in sys.modules:
        sys.modules["nv31"].work = work


def encode_native(w, h, kind):
    from native31 import ISOLATED, encode_xs, encoder, importance
    raw = memoryview(w.to(device="cpu",dtype=torch.bfloat16).contiguous().view(torch.uint8).numpy()).cast("B")
    if kind in ISOLATED or kind.name in ("IQ2_S","IQ3_S"):
        return encode_xs(raw, *w.shape, kind, importance(h))
    return encoder(kind)(raw, *w.shape, kind, 1, None if kind.name in ("NVFP4","Q8_0") else importance(h))


def unpack(data, kind, shape):
    from .quant_repair import _unpack
    return _unpack(np.ascontiguousarray(data), kind, shape, 1., device="cpu")


def encode(w, moments, kind, mode, seed):
    h, z, valid = moments
    if (kind.name in ("IQ2_S","IQ3_S") and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported() and w.shape[1] % 256 == 0):
        from .quant_fast import compete
        from .quant_joint import encode as joint
        from iq31 import iq
        fast = mode == "fast"
        bits = 2 if kind.name == "IQ2_S" else 3
        wt = w.to("cuda:0", dtype=torch.float32).contiguous()
        weights = h.to(wt.device).contiguous()
        z, valid = (x.to(wt.device, dtype=torch.bfloat16).contiguous() for x in (z,valid))
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(seed)
            if fast:
                custom = iq(wt, weights, z, bits)
            else:
                policy = dict(steps=16 if mode=="balanced" else 32,
                              choices=4 if mode=="balanced" else 8, expired=None, guard=True)
                custom = joint(wt, weights, z, bits, policy, validation=valid)[:3]
            _, data, _ = compete(wt, weights, z, valid, kind, custom, pack=True)
            return data.cpu().numpy().reshape(-1)
    return encode_native(w, h, kind)


def moments(names, paths, cols, seed):
    # Fused projections share inputs. Give captured experts equal weight and bound
    # storage to one tensor's moments. Never reuse activations of another width.
    found = [paths[k] for k in names if k in paths]
    sums, z, valid, n = torch.zeros(cols), [], [], 0
    for path in dict.fromkeys(found):
        with np.load(path, allow_pickle=False) as a:
            if a["h"].shape != (cols,) or a["z"].shape[1:] != (cols,) or a["validation"].shape[1:] != (cols,):
                continue
            sums.add_(torch.from_numpy(a["h"]).float())
            n += 1
            if len(z) < 16:
                z.append(torch.from_numpy(a["z"]).float())
                valid.append(torch.from_numpy(a["validation"]).float())
    if n:
        h = (sums / n).clamp_min(1.e-9)
        train, test = torch.cat(z)[:256], torch.cat(valid)[:128]
        if len(train) and len(test) and all(torch.isfinite(t).all() for t in (h,train,test)):
            return (h/h.mean(),train,test), "activations"
    # Algebraic probes estimate weight reconstruction only, never model KL or accuracy.
    gen = torch.Generator().manual_seed(seed)
    a,b = torch.randn((2,32,cols),generator=gen)
    return (torch.ones(cols),a,b), "weight-only"


def scores(w, quant, moments):
    h,z,v = moments
    diff = quant - w
    def ratio(e, ref):
        return float(e.square().sum()/ref.square().sum().clamp_min(1.e-24))
    return dict(nmse=ratio(diff,w), validation=ratio(diff@v.T, w@v.T),
                loss=.84*ratio(diff@z.T,w@z.T)+.16*ratio(diff*h.sqrt(),w*h.sqrt()))


def seed_for(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:8],16)


def measure(gguf, inventory, names, paths, work, mode, job, *, fresh, repairing, aliases=None, model=None):
    from .quant_resume import _json
    import json
    label = "fast" if mode=="fast" else ("balanced" if mode=="balanced" else "high")
    rows = {}
    cache = work / f"measured-{label}.json"
    if cache.is_file():
        data = json.loads(cache.read_bytes())
        if (not fresh and not repairing) or data.get("owner") == job.key:
            rows = data["rows"]
    tasks = {k:layout.choices((aliases or {}).get(k,k),t,"GSQ") for k,t in inventory.items()}
    tasks = {k:v for k,v in tasks.items() if len(v)>1}
    for i,(key,options) in enumerate(tasks.items(),1):
        info = inventory[key]
        if key in rows and set(rows[key]["types"])==set(options) and rows[key]["shape"]==list(info.shape):
            continue
        disk_guard.check(work)
        seed = seed_for(key)
        probe, origin = moments(names.get(key,()), paths,info.shape[-1],seed)
        if model is not None and origin=="activations":
            probe, origin = aligned(model,key,probe,seed)
        w = layout.sampled(info, min(512 if repairing else 256,max(16,2**20//info.shape[-1])))
        if not torch.isfinite(w).all():
            raise ValueError(f"Non-finite sample in {key}")
        types = {}
        for kind in options:
            fmt = gguf.GGMLQuantizationType[kind]
            data = encode(w,probe,fmt,mode,seed)
            measured = scores(w, unpack(data, fmt, tuple(w.shape)), probe)
            if not all(math.isfinite(x) and x>=0 for x in measured.values()):
                raise ValueError(f"Invalid sensitivity {key} {kind}")
            types[kind] = dict(bytes=layout.size(gguf,info,kind),**measured)
        rows[key] = dict(shape=list(info.shape), group=layout.group((aliases or {}).get(key,key)),
                         types=types, measurement=origin, sampled_rows=len(w))
        _json(cache, dict(owner=job.key,rows=rows))
        quant_resume.progress(phase="Capture" if mode=="fast" else "Second",done=i,total=len(tasks))
        if i==1 or i%5==0 or i==len(tasks):
            print(f"GSQ · {label} · {i}/{len(tasks)} · {key} · {origin}",flush=True)
    return {k:rows[k] for k in tasks}


def aligned(model,key,inputs,seed):
    from .quant_portable_capture import GraphUnavailable
    from .quant_portable_graph import align_moments
    try:
        return align_moments(model,key,inputs), "activations"
    except GraphUnavailable:
        # A transposed projection cannot reuse a Hessian in another basis.
        return moments((),{},len(inputs[0]),seed)


def plan(gguf, inventory, rows, profile, budget, mode, aliases=None):
    from .quant_portable_rco import allocate
    fixed, variable, fixed_bytes, params = {}, {}, 0, 0
    for key, info in inventory.items():
        actual = (aliases or {}).get(key,key)
        options = layout.choices(actual,info,profile)
        external = "per_layer_token_embd" in actual or "ngram" in actual
        if not external:
            params += math.prod(info.shape)
        if len(options)==1:
            fixed[key] = options[0]
            if not external:
                fixed_bytes += layout.size(gguf,info,options[0])
            continue
        row = rows[key]
        variable[key] = dict(row, types={kind:row["types"][kind] for kind in options})
    if not variable:
        return fixed, {}
    cap = math.floor(params*budget/8)-fixed_bytes
    selected, details = allocate(variable,profile,max(0,cap),mode)
    result = {**fixed,**selected}
    used = sum(layout.size(gguf,inventory[k],v) for k,v in selected.items())
    details.update(target_bytes=cap+fixed_bytes, matrix_bytes=used, fixed_bytes=fixed_bytes,
                   body_bpw=8*(used+fixed_bytes)/params,overshoot_bytes=max(0,used-cap))
    if used>cap:
        print(f"RCO · {budget:g} bpw target infeasible · minimum {details['body_bpw']:.6f} bpw",flush=True)
    return result, details
