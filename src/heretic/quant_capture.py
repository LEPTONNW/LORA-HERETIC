# SPDX-License-Identifier: AGPL-3.0-or-later
"""Extended importance capture. Keep the 4096-row GSQ/RCO activation interface."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import shutil
import tempfile
import time

import numpy as np
import torch

from . import disk_guard, quant_calibration as cal
from .memory_tiers import allocate_rows, try_buffer
from .project_paths import ROOT
from .quant_sampling import GIB, host_room, device_room

WINDOWS, LENGTH, SAMPLES = 4000, 1024, 4096
RECIPE = "fineweb-stack-sensitivity-4000-v1"


def check_capture(work, job):
    info = json.loads((work/"capture.json").read_bytes())
    if (info.get("recipe") != RECIPE or info.get("train_tokens") != WINDOWS*LENGTH
            or info.get("sampled_train") != SAMPLES or info.get("sequence_length") != LENGTH
            or job and info.get("tokenizer") != job.state["identity"]["tokenizer"]):
        raise ValueError("Incompatible expanded sensitivity capture")
    if job:
        _pin(job, info["token_sha256"])


def _pin(job, digest):
    if job.state.get("capture_token_hash", digest) != digest:
        raise ValueError("Sensitivity calibration tokens changed on resume")
    if "capture_token_hash" not in job.state:
        job.save(capture_token_hash=digest)


def mix(folder, cache, tokenizer_id):
    from .quant_plus_mix import collect_mix
    from .quant_sources import CODE

    if cache.resolve() != cache:
        raise ValueError("Unsafe token cache directory")
    cache.mkdir(parents=True, exist_ok=True)
    ids, tok, order, _, origin, topics, counts = collect_mix(
        folder, cache, tokenizer_id, WINDOWS, "GSQ · sensitivity")
    if ids.shape != (WINDOWS,LENGTH):
        raise ValueError("Incomplete 4,096,000-token calibration mix")
    # Preserve the per-topic mix in both raw and chat samples, including Korean.
    pos = np.tile(np.arange(LENGTH, dtype="<i4"), (WINDOWS,1))
    seg = np.zeros_like(pos)
    seen = Counter()
    chat_count = 0
    for i, label in enumerate(order):
        if seen[label] % 2:
            length = (128,256,512)[chat_count%3]
            ids[i], pos[i], seg[i] = cal._chat_window(tok, "code" if label in CODE else label, ids[i], length)
            chat_count += 1
        seen[label] += 1
    if len({hashlib.sha256(row).digest() for row in ids}) != WINDOWS:
        raise ValueError("Duplicate sensitivity inputs")
    digest = hashlib.sha256()
    for array in (ids, pos, seg):
        digest.update(array.tobytes())
    info = dict(recipe=RECIPE, windows=dict(topics), code_windows={k:counts[k] for k in CODE},
                tokenizer=tokenizer_id, sources=origin, chat_windows=chat_count,
                token_sha256=digest.hexdigest(), importance_mass_floor=.95,
                context_windows=dict(Counter(str(LENGTH//(int(x)+1)) for x in seg[:, -1])))
    return tuple(torch.from_numpy(x).long() for x in (ids,seg,pos)), info


def sample_positions(seg, dev_windows, dev_samples, seed):
    # Each window contributes once. Spread 96 additional samples across
    # randomly chosen windows without overwriting or repeating a position.
    rng = torch.Generator().manual_seed(seed)
    extra = set(torch.randperm(WINDOWS,generator=rng)[:SAMPLES-WINDOWS].tolist())
    fixed = cal.fast_samples(seg.numpy())
    keep = []
    for i in range(WINDOWS):
        pool = torch.tensor(fixed[i]) if i in fixed else torch.arange(LENGTH)
        keep.append(pool[torch.randperm(len(pool),generator=rng)[:1+int(i in extra)]].sort().values)
    # Match the held-out positions of the previous Fast measurement exactly.
    rng.manual_seed(seed)
    for _ in range(64):
        torch.randperm(LENGTH, generator=rng)
    for _ in range(dev_windows):
        keep.append(torch.randperm(LENGTH,generator=rng)[:dev_samples//dev_windows].sort().values)
    return keep


@contextmanager
def streams(folder, n, width, batch, device=None, *, safe=False):
    """Keep contiguous batches on the compute device before spilling to the host."""
    row = LENGTH*width*2
    parts = []
    count = 0

    def take(target, room):
        nonlocal count
        rows = max(0, int(room)//row)
        if rows < n-count:
            rows -= rows % batch
        slab = allocate_rows(min(n-count, rows), batch, lambda k: torch.empty(
            (k, LENGTH, width), dtype=torch.bfloat16, device=target))
        if slab is not None:
            parts.append((count, slab))
            count += len(slab)

    # Leave space for the decoder, masks, embeddings and CUDA workspace.
    if device is not None and device.type == "cuda" and not safe:
        take(device, device_room(device) - 8*GIB)
    gpu = count
    if count < n:
        from .bf16_cache import prioritize
        take("cpu", prioritize((n-count)*row + 4*GIB, lambda: host_room(85)) - 4*GIB)
    need = (n-count)*row
    if need and shutil.disk_usage(folder).free < need + 26*GIB:
        raise OSError(f"GSQ · 임시 출력 및 활성값 캐시에 {26+need/GIB:.1f} GiB 필요")
    print(f"GSQ · residuals · VRAM {gpu*row/GIB:.2f} GiB · "
          f"RAM {(count-gpu)*row/GIB:.2f} GiB · SSD {need/GIB:.2f} GiB", flush=True)
    if not need:
        yield parts
        return
    disk_guard.check(folder)
    with tempfile.TemporaryFile(dir=folder) as file:
        file.truncate(need)
        mapped = np.memmap(file,mode="r+",dtype=np.uint16,shape=(n-count,LENGTH,width))
        yield [*parts, (count,torch.from_numpy(mapped).view(torch.bfloat16))]


@torch.inference_mode()
def capture_large(job):
    import dense31 as d
    import capture_dense31 as c
    from .quantization import tokenizer_hash

    start = time.monotonic()
    token_id = tokenizer_hash(d.cfg)
    train, info = mix(d.cfg, ROOT/"cache"/"gsq-plus",token_id)
    if job:
        _pin(job,info["token_sha256"])
    validation = c._batch(c.Tokenizer.from_file(str(d.cfg/"tokenizer.json")), True)
    ids, seg, pos = (torch.cat(fields) for fields in zip(train,validation,strict=True))
    keep = sample_positions(train[1],c.DEV_WINDOWS,c.DEV_SAMPLES,c.SEED)
    if c.SAMPLES != SAMPLES or len(keep) != len(ids):
        raise ValueError("Unexpected sensitivity sample layout")
    d.save_file(dict(train=train[0],validation=validation[0],positions=pos,segments=seg,
                     keep=torch.cat([idx+i*LENGTH for i,idx in enumerate(keep)])),
                d.work/"calibration_ids.safetensors")
    tc = c.Gemma4TextConfig(**json.loads((d.cfg/"config.json").read_bytes())["text_config"])
    if tc.num_kv_shared_layers or tc.sliding_window < LENGTH:
        raise ValueError("Incompatible sliding attention configuration")
    tc._attn_implementation = "sdpa"
    device = torch.device(d.dev)
    batch = 4 if device.type == "cuda" and device_room(device) > 12*GIB else 1

    def run(safe):
        with streams(d.work, len(ids), tc.hidden_size, batch, device, safe=safe) as stream:
            _embed(d, stream, ids, tc.hidden_size, device)
            _capture(d,c,tc,stream,seg,pos,keep,batch,start,safe=safe)

    retry = False
    try:
        run(False)
    except torch.cuda.OutOfMemoryError:
        if device.type != "cuda":
            raise
        retry = True
    if retry:
        # Release the traceback and all partially updated batches. Replay the
        # exact same token IDs and sampling positions from the embedding.
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print("GSQ · CUDA OOM · retry capture without a GPU residual cache", flush=True)
        run(True)
    d.savejson(d.work/"capture.json",dict(schema=2,input=d.cfg.name,signature=d.store.signature,
               layers=60,train_tokens=WINDOWS*LENGTH,validation_tokens=validation[0].numel(),
               sequence_length=LENGTH,sampled_train=SAMPLES,sampled_validation=c.DEV_SAMPLES,
               seed=c.SEED,seconds=time.monotonic()-start,**info))

def _embed(d, stream, ids, width, device):
    key = d.pre+"embed_tokens.weight"
    embedding = None
    if device.type == "cuda" and stream[0][1].is_cuda:
        from .layer_stream import CHUNK
        entry = d.store.entries[key]
        if entry.dtype != "BF16":
            raise ValueError(key)
        if device_room(device) >= entry.length + GIB:
            embedding = try_buffer(lambda: entry.load(device, d.bf, bytearray(CHUNK)))
    if embedding is None:
        embedding = d.read(key, "cpu")
    scale = torch.tensor(width**.5, dtype=d.bf, device=embedding.device)
    for offset, chunk in stream:
        for a in range(0, len(chunk), 8):
            block = chunk[a:a+8]
            indices = ids[offset+a:offset+a+len(block)].to(embedding.device)
            block.copy_(embedding[indices].mul_(scale))


def _capture(d,c,tc,stream,seg,pos,keep,batch,start,*,safe=False):
    rope = c.Gemma4TextRotaryEmbedding(tc,device=d.dev)
    causal = torch.ones((LENGTH,LENGTH),device=d.dev,dtype=torch.bool).triu(1)
    contexts, batches = {}, []
    offset = 0
    for base, chunk in stream:
        for a in range(0,len(chunk),batch):
            i = base+a
            v = chunk[a:a+batch]
            j = i+len(v)
            if i < WINDOWS < j:
                raise ValueError("Validation leaked into importance capture")
            key = (seg[i:j].numpy().tobytes(),pos[i:j].numpy().tobytes())
            if key not in contexts:
                s, p = seg[i:j].to(d.dev), pos[i:j].to(d.dev)
                blocked = causal | (s[:,:,None] != s[:,None,:])
                mask = torch.zeros_like(blocked,dtype=d.bf).masked_fill_(blocked,torch.finfo(d.bf).min)[:,None]
                angles = {t:rope(mask,p,t) for t in set(tc.layer_types)}
                contexts[key] = mask,p,angles
            idx = torch.cat([k*LENGTH+x for k,x in enumerate(keep[i:j])]).to(d.dev)
            batches.append((i,v,contexts[key],idx,offset))
            offset += len(idx)
    if offset != SAMPLES+c.DEV_SAMPLES:
        raise ValueError("Wrong number of activation rows")

    for layer in range(tc.num_hidden_layers+1):
        out, moments = {}, {}
        residual = torch.zeros(2,device=d.dev,dtype=torch.float64)

        def collect(group,values):
            flat = values.flatten(0,1)
            if group not in moments:
                out[group] = torch.empty((SAMPLES+c.DEV_SAMPLES,flat.shape[1]),dtype=d.bf)
                moments[group] = torch.zeros(flat.shape[1],device=d.dev)
            out[group][offset:offset+len(idx)].copy_(flat.index_select(0,idx))
            if i < WINDOWS:
                moments[group].add_(flat.float().square().sum(0),alpha=1/(WINDOWS*LENGTH))

        head = layer == tc.num_hidden_layers
        if head:
            block = c.Gemma4RMSNorm(tc.hidden_size,eps=tc.rms_norm_eps).to(d.dev,d.bf)
            block.weight.copy_(d.read(d.pre+"norm.weight"))
        else:
            with torch.device("meta"):
                block = c.Gemma4TextDecoderLayer(tc,layer)
            weights = d.layerweights(layer,d.dev,safe=True) if safe else d.layerweights(layer,d.dev)
            block.load_state_dict(weights,strict=True,assign=True)
            del weights
            for mod, tag in ((block.self_attn.q_proj,"attn_in"),(block.self_attn.o_proj,"attn_out"),
                             (block.mlp.gate_proj,"mlp_in"),(block.mlp.down_proj,"mlp_out")):
                mod.register_forward_pre_hook(lambda _,args,tag=tag:collect(tag,args[0]))
            del mod
        block.eval()
        for i, target, (mask,p,angles), idx, offset in batches:
            if i % 100 == 0:
                disk_guard.check()
                print(f"GSQ · calibration {layer+1}/61 · {i}/{WINDOWS} windows",flush=True)
            v = target.to(d.dev)
            if head:
                collect("head",block(v))
            else:
                y = block(v,position_embeddings=angles[tc.layer_types[layer]],attention_mask=mask,
                          position_ids=p,shared_kv_states=c.KVSharingDict(None))
                if i < WINDOWS:
                    residual[0] += (y.float()-v.float()).square().mean()*(len(v)/WINDOWS)
                    residual[1] += y.float().square().mean()*(len(v)/WINDOWS)
                target.copy_(y)
        del block
        if len(moments) != (1 if head else 4):
            raise ValueError("Missing activation hook")
        for key,moment in moments.items():
            if not torch.isfinite(moment).all() or not torch.isfinite(out[key]).all():
                raise ValueError("Non-finite sensitivity capture")
            out[key+"_ms"] = moment.cpu()
        if not head:
            out.update(residual_ms=residual[:1].cpu().clone(),output_ms=residual[1:].cpu().clone())
        dest = d.work/"head.safetensors" if head else d.capture_name(layer)
        partial = dest.with_suffix(".partial")
        d.save_file(out,partial)
        partial.replace(dest)
        print(f"GSQ · calibration {layer+1}/61 · {time.monotonic()-start:.0f}s",flush=True)
