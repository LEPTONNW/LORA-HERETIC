# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in Windows CUDA parity + latency checks using only generated tensors."""
import ctypes
from contextlib import contextmanager
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch


@unittest.skipUnless(os.environ.get("HERETIC_TEST_CUDA") == "1" and torch.cuda.is_available(),
                     "opt in on a CUDA machine with bundled GGML")
class CudaParity(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]/"양자화도구"
        self.enterContext(patch.object(sys, "path", [str(root/"llama.cpp-b12977/gguf-py"),*sys.path]))
        import gguf
        self.gguf = gguf
        lib = ctypes.CDLL(str(root/"bin-b12977/ggml-base.dll"))
        self.d = NS(bf=torch.bfloat16)
        self.enterContext(patch.dict(sys.modules, dense31=self.d, native31=NS(library=lambda:lib)))
        self.device = torch.device("cuda:0")
        torch.empty(1,device=self.device)

    def test_native_parity(self):
        from heretic import quant_cuda as c
        from heretic.quant_repair import _unpack
        for name in c._LAYOUT:
            with self.subTest(name=name):
                kind = self.gguf.GGMLQuantizationType[name]
                width,size = self.gguf.GGML_QUANT_SIZES[kind]
                raw = np.random.default_rng(123).integers(0,256,(511,size),dtype=np.uint8)
                for offset in c._LAYOUT[name][1:]:
                    raw[:,offset:offset+2].view("<f2")[:] = -.021
                if name == "IQ1_M":
                    raw[:,55] = (raw[:,55]&15)|0x30
                shape = (511,width)
                expected = _unpack(raw,kind,shape,1.,device="cpu")
                self.assertIsNone(c.decode(raw,kind,shape,torch.device("cpu")))
                self.assertIsNone(c.decode(raw[:-1],kind,shape,self.device))
                result = c.decode(raw,kind,shape,self.device)
                self.assertIsNotNone(result)
                self.assertTrue(torch.equal(expected,result.cpu()))
                from heretic.quant_block import Packed
                from heretic.quant_codes import expand, SPECS
                if name in SPECS:
                    item = Packed(raw[:,None,:],kind,shape,width)
                    table = expand(item,torch.device("cpu"))
                    self.assertTrue(torch.equal(table,expand(item,self.device).cpu()))

    def test_kl_gradient_and_joint_replay(self):
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4TextDecoderLayer, Gemma4TextConfig, Gemma4TextRotaryEmbedding, KVSharingDict)
        from heretic import quant_block as block, quant_high as hq, quant_kl as kl
        from heretic.quant_repair import _unpack
        from heretic.quant_pipeline import Transfers
        self.enterContext(patch.dict(sys.modules,capture_dense31=NS(
            Gemma4TextDecoderLayer=Gemma4TextDecoderLayer,KVSharingDict=KVSharingDict)))
        torch.manual_seed(95)
        device = self.device
        cfg = Gemma4TextConfig(hidden_size=1024,num_hidden_layers=4,intermediate_size=4096,
                 num_attention_heads=16,num_key_value_heads=4,head_dim=64,global_head_dim=128,
                 num_global_key_value_heads=4,attention_k_eq_v=True,hidden_size_per_layer_input=0,
                 layer_types=["sliding_attention","full_attention"]*2,sliding_window=128)
        cfg._attn_implementation = "eager"
        dtype = self.d.bf
        tensors, entries, names, hdr, rest, paths = {}, {}, {}, {}, {}, {}
        rng = np.random.default_rng(88)
        def packed(shape, name):
            kind = self.gguf.GGMLQuantizationType[name]
            w,z = self.gguf.GGML_QUANT_SIZES[kind]
            data = rng.integers(0,256,(shape[0],shape[1]//w,z),dtype=np.uint8)
            data[...,:2].view("<f2")[:] = .00015
            return NS(data=data,kind=kind,tensor_type=kind,n_elements=shape.numel())
        for i in range(cfg.num_hidden_layers):
            state = Gemma4TextDecoderLayer(cfg,i).to(dtype).state_dict()
            paths[i] = {}
            for local, value in state.items():
                key = f"layer.{i}."+local
                paths[i][local] = names[key] = key
                hdr[key] = dict(shape=value.shape)
                if local in block.NAMES.values():
                    entries[key] = NS(shape=value.shape,dtype="BF16",load=lambda *a,v=value:v)
                    tensors[key] = packed(value.shape,"IQ2_S")
                else:
                    rest[key] = value
        self.d.paths = paths.__getitem__
        self.d.hdr = hdr
        self.d.read = lambda key,dst=device: rest[key].to(dst)
        def pair(key, *_a, **_kw):
            t = tensors[key]
            return None,_unpack(t.data,t.kind,hdr[key]["shape"],1.,device="cpu").to(dtype)
        reader = NS(store=NS(entries=entries),tensors=tensors,names=names,pair=pair)
        pos = torch.arange(64).repeat(8,1)
        seg = torch.zeros_like(pos)
        x = torch.randn(8,64,cfg.hidden_size,dtype=dtype)
        layout = hq.spans([1]*len(x))
        key = paths[0][block.NAMES["down"]]
        obj = object.__new__(kl.ModelKL)
        obj.device,obj.dtype,obj.cfg,obj.reader = device,dtype,cfg,reader
        obj.keys,obj.alternatives = {key:0},{key:packed(hdr[key]["shape"],"IQ3_S")}
        obj.pos = pos.to(device)
        obj.mask = torch.zeros(1,1,64,64,dtype=dtype,device=device).masked_fill_(
            torch.ones(64,64,device=device,dtype=torch.bool).triu(1),torch.finfo(dtype).min).expand(len(x),-1,-1,-1)
        rope = Gemma4TextRotaryEmbedding(cfg,device=device)
        obj.angles = {kind:rope(obj.mask,obj.pos,kind) for kind in set(cfg.layer_types)}
        obj.training,obj.projection_observer = True,None
        adjoint = torch.randn_like(x,device=device)
        def backward():
            gates = torch.tensor([.23],device=device,requires_grad=True)
            grad = torch.zeros_like(gates)
            with Transfers(device,1) as pipe:
                for i,weights in pipe.layers([0],lambda i,up:obj.read_layer(i,(),backward=True,upload=up)):
                    with pipe.lane(0):
                        out = obj._backward_layer(i,x,gates,adjoint,grad,prepared=weights)
                    pipe.join()
            return [out,grad]
        def replay():
            history = []
            out = hq.replay(reader,cfg,0,4,x,pos,seg,layout,device,1,history=history)
            return [*history,out]
        @contextmanager
        def path(fast):
            with patch.dict(os.environ,HERETIC_CUDA_UNPACK=str(int(fast))):
                if fast:
                    yield
                else:
                    with patch("heretic.quant_sampling.device_room",return_value=0):
                        yield
        for fn in (backward,replay):
            times = {False:[], True:[]}
            for j in range(6):
                for fast in (bool(j%2), not j%2):
                    with path(fast):
                        torch.cuda.synchronize(device)
                        start = time.perf_counter()
                        result = fn()
                        torch.cuda.synchronize(device)
                        if j:
                            times[fast].append((time.perf_counter()-start)*1000)
                        if not j and not fast:
                            expected = [y.cpu() for y in result]
                        if fast:
                            self.assertTrue(all(y.is_cuda for y in result))
                        for a,b in zip(expected,result,strict=True):
                            self.assertTrue(torch.isfinite(b).all())
                            torch.testing.assert_close(a,b.cpu(),atol=0,rtol=0)
            old,new = (statistics.median(v) for v in times.values())
            print(f"{fn.__name__} median over 5 · {old:.2f} → {new:.2f} ms · {old/new:.2f}x",flush=True)
