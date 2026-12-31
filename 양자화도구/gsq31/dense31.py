"""Heretic bridge for the original 31B layerwise GSQ/RCO scripts."""
from pathlib import Path
import os, json, time, math, hashlib
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from heretic.layer_stream import Checkpoint
from heretic.project_paths import QUANT_TOOLS
from heretic.trial_gguf import _tools

root = Path(__file__).resolve().parent
cfg = Path(os.environ['HERETIC_GSQ_INPUT'])
work = Path(os.environ['HERETIC_GSQ_WORK'])
store = Checkpoint(cfg)
if store.signature != os.environ['HERETIC_GSQ_SIGNATURE']:
    raise ValueError('양자화 대상이 변경되었습니다.')
gguf, Gemma4Model, WriterState = _tools()
torch.set_num_threads(6)
torch.manual_seed(314159)
dev = 'cuda:0'
bf = torch.bfloat16
pre = 'model.language_model.'
hdr = {k:dict(dtype=e.dtype,shape=e.shape) for k,e in store.entries.items()}

def read(name,device=dev):
    entry = store.entries[name]
    if entry.dtype != 'BF16':
        raise ValueError(name)
    return entry.load(torch.device('cpu'),bf,None).to(device)

def paths(layer):
    p=f'{pre}layers.{layer}.'
    return {k[len(p):]:k for k in hdr if k.startswith(p)}
def layerweights(layer,device=dev,*,safe=False):
    if safe or torch.device(device).type != "cuda":
        return {n:read(k,device) for n,k in paths(layer).items()}
    from heretic.quant_bf16 import cached_matrix
    weights = {}
    for local, key in paths(layer).items():
        value = cached_matrix(store,key,device)
        weights[local] = value if value is not None else read(key,device)
    return weights
def group(name):
    if name.endswith('o_proj.weight'):return 'attn_out'
    if name.endswith('down_proj.weight'):return 'mlp_out'
    return 'attn_in' if 'self_attn' in name else 'mlp_in'
def capture_name(i):
    return work/f'activation-{i:02}.safetensors'
def savejson(path,data):
    partial=path.with_suffix('.tmp')
    partial.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    partial.replace(path)
