# SPDX-License-Identifier: AGPL-3.0-or-later
"""Project decoded GGUF rows back to HF graph operands, including MoE fusions."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
import torch

from . import quant_portable_encode as codec
from .quant_portable_capture import GraphUnavailable


class _Links(dict):
    """Keep original projection keys and the inverse input-channel permutation."""

    def __init__(self, grouped, inverse, mla):
        super().__init__(grouped)
        self.inverse = inverse
        self.mla = mla


def _trace(model, root, source, dest):
    def markers(t):
        if id(t) in model.hf_operands:
            return source(model.hf_operands[id(t)][0], tuple(t.shape))
        if isinstance(t, (list,tuple)):
            return type(t)(markers(x) for x in t)
        if not hasattr(type(t), "_recurse_apply"):
            return t
        if t._data is not None or t._func is None or not t._args:
            raise GraphUnavailable(f"Non-symbolic projection {dest}")
        return t._func(*markers(t._args), **t._kwargs)
    return markers(root)


def columns(model, key):
    """Trace HF -> GGUF input coordinates separately from output row markers.

    Qwen DeltaNet stores value heads grouped by K in HF and tiled in GGUF.
    A row-only trace cannot detect the resulting out_proj column permutation.
    """
    if hasattr(model, "original_names"):
        return None
    cache = vars(model).setdefault("_input_columns", {})
    if key in cache:
        return cache[key]
    root = model.gguf_operands.get(key)
    if root is None or id(root) in model.hf_operands or type(root).__name__ == "LazyChunkedTensor":
        return None
    width = int(root.shape[-1])

    def mark(_, shape):
        if shape[-1] != width:
            raise GraphUnavailable(f"Input channel count changed in {key}")
        return torch.arange(1, width+1, dtype=torch.float32).expand(shape)

    tags = _trace(model, root, mark, key)
    vector = tags[(0,) * (tags.ndim-1)].clone()
    index = vector.long() - 1
    if (not torch.equal(index.sort().values, torch.arange(width))
            or not torch.equal(vector, (index+1).to(vector))
            or not torch.equal(tags, vector.expand_as(tags))):
        raise GraphUnavailable(f"Non-permutation input transform in {key}")
    cache[key] = None if torch.equal(index, torch.arange(width)) else index
    return cache[key]


def align_moments(model, key, moments):
    index = columns(model, key)
    if index is None:
        return moments
    return tuple(t.index_select(-1, index.to(t.device)) for t in moments)


def _route(model, store, dest, sources, shape):
    cols = shape[-1]
    nr = math.prod(shape[:-1])
    if not sources:
        raise GraphUnavailable(f"No source projection for {dest}")
    if hasattr(model,"original_names"):
        return [(sources[0],slice(None),slice(None))]
    root = model.gguf_operands.get(dest)
    if root is None:
        raise GraphUnavailable(f"Missing graph for {dest}")
    if id(root) in model.hf_operands and tuple(store.entries[sources[0]].shape)==tuple(shape):
        return [(sources[0],slice(None),slice(None))]
    boundaries = [0]
    for key in sources:
        dims = store.entries[key].shape
        if not dims or dims[-1]!=cols:
            raise GraphUnavailable(f"Column transformation in {dest}")
        boundaries.append(boundaries[-1]+math.prod(dims[:-1]))
    if boundaries[-1]>=2**24:
        raise GraphUnavailable(f"Too many rows to trace losslessly: {dest}")

    def mark(key, shape):
        i = sources.index(key)
        # Only O(rows) storage for ordinary views, including fused gate/up slices.
        return torch.arange(boundaries[i]+1,boundaries[i+1]+1,dtype=torch.float32).reshape(
            *shape[:-1],1).expand(shape)

    tagged = _trace(model, root, mark, dest)
    ids = tagged[...,0].reshape(-1).long().numpy()-1
    if (len(ids)!=nr or ids.min()<0 or ids.max()>=boundaries[-1]
            or not torch.equal(tagged[...,0],tagged[...,-1])
            or not torch.equal(tagged[...,0],tagged[...,cols//2])):
        raise GraphUnavailable(f"Non-rowwise transform in {dest}")
    result = []
    for i,key in enumerate(sources):
        positions = np.flatnonzero((ids>=boundaries[i]) & (ids<boundaries[i+1]))
        if not len(positions):
            continue
        original = ids[positions]-boundaries[i]
        def compress(x):
            if len(x)==1 or (x[-1]-x[0]==len(x)-1 and np.all(np.diff(x)==1)):
                return slice(int(x[0]),int(x[-1]+1))
            return torch.from_numpy(x.copy())
        result.append((key,compress(positions),compress(original)))
    return result


def routes(model, store, names, inventory, plan):
    links = defaultdict(list)
    inverse = {}
    mla = {}
    for key,kind in plan.items():
        info = inventory[key]
        if kind==info.dtype.name or (key=="per_layer_token_embd.weight" and store.qwen4):
            continue
        # Native MLA represents Wkv_b as [heads,rank,q] and [heads,v,rank].
        # Either slice may be left unquantized when a dimension is unaligned.
        if (key.endswith((".attn_k_b.weight",".attn_v_b.weight"))
                and len(names.get(key,()))==1 and names[key][0].endswith(".kv_b_proj.weight")):
            src = names[key][0]
            k = key.replace(".attn_v_b.",".attn_k_b.")
            v = key.replace(".attn_k_b.",".attn_v_b.")
            if k not in inventory or v not in inventory or names.get(k) != names.get(v):
                raise GraphUnavailable(f"Missing MLA half for {src}")
            n,rank,q = inventory[k].shape
            nv,width,rv = inventory[v].shape
            if (n!=nv or rank!=rv or tuple(store.entries[src].shape)!=(n*(q+width),rank)):
                raise GraphUnavailable(f"Unexpected MLA shape for {src}")
            mla[src]=(n,rank,q,width,k if plan[k]!=inventory[k].dtype.name else None,
                     v if plan[v]!=inventory[v].dtype.name else None)
            continue
        order = columns(model, key)
        if order is not None:
            inverse[key] = order.argsort()
        for source, gg, hf in _route(model, store, key, names.get(key,[]), info.shape):
            links[source].append((key,gg,hf))
    # Every referenced projection must be reconstructed once, in full.
    for source, chunks in links.items():
        if len(chunks)==1 and chunks[0][2]==slice(None):
            continue
        seen = torch.zeros(math.prod(store.entries[source].shape[:-1]),dtype=torch.uint8)
        for _,_,part in chunks:
            if isinstance(part,torch.Tensor) and len(torch.unique(part))!=len(part):
                raise GraphUnavailable(f"Duplicate rows mapped to {source}")
            seen[part] += 1
        if not (seen==1).all():
            raise GraphUnavailable(f"Incomplete row mapping for {source}")
    for src,(_,_,_,_,k,v) in mla.items():
        if src in links:
            raise GraphUnavailable(f"Overlapping MLA mappings for {src}")
        links[src] = [(dest,slice(None),slice(None)) for dest in (k,v) if dest]
    return _Links(links, inverse, mla)


class Weights:
    def __init__(self, gguf, path, links, plan):
        self.gguf = gguf
        self.reader = gguf.GGUFReader(str(path))
        self.tensors = {t.name:t for t in self.reader.tensors}
        self.links = links
        self.inverse = getattr(links, "inverse", {})
        self.mla = getattr(links, "mla", {})
        self.plan = plan
        self.gains = {}
        self.overrides = {}

    def decoded(self, key, device, dtype, part=slice(None)):
        t = self.tensors[key]
        cols = int(t.shape[0])
        data = self.overrides.get(key,t.data).reshape(-1,t.n_bytes//(t.n_elements//cols))
        if isinstance(part,torch.Tensor):
            data = data[part.detach().cpu().numpy()]
        else:
            data = data[part]
        out = torch.empty((len(data),cols),device=device,dtype=dtype)
        for start in range(0,len(data),2048):
            tile = data[start:start+2048]
            out[start:start+len(tile)].copy_(codec.unpack(tile,t.tensor_type,(len(tile),cols)))
        gain = self.gains.get(key)
        if gain is not None:
            if gain.numel()==1:
                out = out*gain.to(out)
            else:
                indices = part.to(gain.device) if isinstance(part,torch.Tensor) else part
                out = out*gain.reshape(-1)[indices].reshape(-1,1).to(out)
        return out

    def _hf(self, key, original, part):
        value = self.decoded(key, original.device, original.dtype, part)
        order = self.inverse.get(key)
        return value if order is None else value.index_select(-1, order.to(value.device))

    def load_complete(self,key,shape,device,dtype):
        # routes() has checked every source row is covered exactly once. A
        # partial MLA projection still needs the unchanged BF16 half.
        if key not in self.links or (key in self.mla and not all(self.mla[key][-2:])):
            return None
        descriptor = torch.empty((),device=device,dtype=dtype).expand(tuple(shape))
        return self(key,descriptor)

    def __call__(self,key,original):
        if key in self.mla:
            n,rank,q,width,k,v = self.mla[key]
            key_part,value_part = original.reshape(n,q+width,rank).split([q,width],dim=1)
            if k:
                key_part = self.decoded(k,original.device,original.dtype).view(n,rank,q).transpose(1,2)
            if v:
                value_part = self.decoded(v,original.device,original.dtype).view(n,width,rank)
            return torch.cat((key_part,value_part),dim=1).reshape_as(original)
        parts = self.links.get(key)
        if not parts:
            return original
        if len(parts)==1 and parts[0][2]==slice(None):
            return self._hf(parts[0][0],original,parts[0][1]).reshape_as(original)
        y = torch.empty_like(original).reshape(-1,original.shape[-1])
        for gg,idx,where in parts:
            y[where] = self._hf(gg,original,idx)
        return y.reshape_as(original)

    def lookup(self, rows):
        # Same independent Q8_0 row encoder as the Qwen4 PLE byte stream.
        kind = self.plan.get("per_layer_token_embd.weight")
        if not kind:
            return rows
        if kind!="Q8_0":
            raise GraphUnavailable("Unexpected paged embedding encoding")
        fmt = self.gguf.GGMLQuantizationType[kind]
        matrix = rows.reshape(-1,rows.shape[-1])
        out = torch.empty_like(matrix)
        for pos in range(0,len(matrix),1024):
            part = matrix[pos:pos+1024]
            raw = codec.encode_native(part,None,fmt)
            out[pos:pos+len(part)].copy_(codec.unpack(raw,fmt,tuple(part.shape)))
        return out.reshape_as(rows)
