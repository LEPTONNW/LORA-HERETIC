# SPDX-License-Identifier: AGPL-3.0-or-later
"""Keep one long chat intact through BF16 reference, IQ capture and scale gradients."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from .quant_refine_data import UNIT, SHORT, LONG_UNITS


def extent(model, indices, limit):
    """Bound a batch without crossing a layout boundary or splitting a long chat."""
    if not getattr(model, "prompt_mix", False):
        return min(len(indices),limit)
    labels = model.refine_domains
    if labels[indices[0]] == "long":
        group = indices[:LONG_UNITS]
        if (len(group) != LONG_UNITS or any(labels[i] != "long" for i in group)
                or group != list(range(group[0],group[0]+LONG_UNITS))
                or model.training[1][group[0],0] != 0):
            raise ValueError("Split long-context calibration chat")
        return LONG_UNITS
    for i,k in enumerate(indices[:limit]):
        if labels[k] == "long":
            return i
    return min(len(indices),limit)


def _attention(module, query, key, value, attention_mask, dropout=0., scaling=None,
               sliding_window=None, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    if attention_mask is not None or dropout:
        raise ValueError("Expected independent causal chats without dropout")
    n = query.shape[2]
    if n <= SHORT and (not sliding_window or n <= sliding_window):
        return sdpa_attention_forward(module,query,key,value,None,scaling=scaling,is_causal=True)

    # Only slice queries. Every query still sees its causal KV prefix (or its
    # sliding window). Rebuild the attention tile during the layer backward.
    tile = 512 if sliding_window else 256
    if module.config._refine_safe:
        tile //= 2
    def attend(q,k,v):
        stop = k.shape[2]
        qi = torch.arange(stop-q.shape[2],stop,device=q.device)[:,None]
        ki = torch.arange(stop,device=q.device)[None,:]
        invalid = ki > qi
        if sliding_window:
            invalid |= ki <= qi-sliding_window
        mask = q.new_zeros(invalid.shape).masked_fill_(invalid,torch.finfo(q.dtype).min)
        return sdpa_attention_forward(module,q,k,v,mask[None,None],scaling=scaling,is_causal=False)[0]

    outputs = []
    for i in range(0,n,tile):
        end = min(n,i+tile)
        start = max(0,i-sliding_window+1) if sliding_window else 0
        args = query[:,:,i:end],key[:,:,start:end],value[:,:,start:end]
        out = (checkpoint(attend,*args,use_reentrant=False,preserve_rng_state=False)
               if torch.is_grad_enabled() else attend(*args))
        outputs.append(out)
    return torch.cat(outputs,dim=1),None


def bind(model):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    name = "heretic_prompt_sdpa"
    if name not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(name,_attention)
    model.cfg._attn_implementation = name
    model.prompt_mix = True


def inputs(model, ids, pos, seg, scored):
    if (ids.shape[1]!=UNIT or scored is None or scored.shape!=(len(ids),UNIT//model.stride)
            or model.cfg.num_kv_shared_layers):
        raise ValueError("Invalid full-span refinement inputs")
    model.cfg._refine_safe = model.safe
    long = bool(seg[0,-1] == 0)
    length = LONG_UNITS*UNIT if long else SHORT
    if long and len(ids)!=LONG_UNITS:
        raise ValueError("Expected one complete long prompt")
    used = torch.zeros_like(ids,dtype=torch.bool).scatter_(1,scored,True)
    pos = pos.reshape(-1,length)
    if not torch.all(pos == torch.arange(length,device=pos.device)):
        raise ValueError("Incorrect calibration position reset")
    model.pos, model.used, model.mask = pos, used.reshape_as(pos), None
    stub = torch.empty(1,device=ids.device,dtype=model.dtype)
    model.angles = {kind:model.rope(stub,pos,kind) for kind in set(model.cfg.layer_types)}
    return ids.reshape_as(pos)
