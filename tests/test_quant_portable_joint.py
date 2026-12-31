# SPDX-License-Identifier: AGPL-3.0-or-later
import ctypes
import json
import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_portable_joint as joint
from heretic.project_paths import QUANT_TOOLS
from heretic.quant_budget import WIDE_ORDER
from heretic.quant_codes import read_ids


class PortableJointTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gguf = joint.layout.converter()[0]
        folder = QUANT_TOOLS/"bin-b12977"
        with os.add_dll_directory(str(folder)):
            cls.gg = ctypes.CDLL(str(folder/"ggml-base.dll"))
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, cls.previous)

    @classmethod
    def decode(cls,p):
        suffix = p.kind.name.lower().removesuffix("_k") + ("_K" if p.kind.name.endswith("_K") else "")
        fn = getattr(cls.gg, "dequantize_row_"+suffix)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        fn.restype = None
        out = np.empty(p.shape, dtype=np.float32)
        fn(p.data.ctypes.data, out.ctypes.data, out.size)
        return torch.from_numpy(out)

    def propose(self, data, fmt, w, valid, step=0, mode="high"):
        q = self.gguf.GGMLQuantizationType
        info = SimpleNamespace(dtype=q.F32,shape=w.shape,tensor=w)
        z = torch.eye(w.shape[-1])
        inputs = torch.ones(len(z)), z, valid
        tensor = SimpleNamespace(data=data,tensor_type=q[fmt],n_elements=w.size)
        with patch.object(joint.Packed,"decode",lambda p:self.decode(p)):
            out, record = joint.propose(SimpleNamespace(block_count=8),"blk.2.ffn_gate_exps.weight",
                                        info,tensor,inputs,mode,step,"cpu")
        json.dumps(record,allow_nan=False)
        return out, record

    def test_exact_bytes_all_wide_format_scales(self):
        q = self.gguf.GGMLQuantizationType
        for kind in [*WIDE_ORDER,"Q6_K","Q3_K","Q5_K"]:
            with self.subTest(kind=kind):
                width,size = self.gguf.GGML_QUANT_SIZES[q[kind]]
                raw = np.full((4,256//width,size),0x11,dtype=np.uint8)
                if kind=="IQ1_M":
                    raw[...,48:56].view("<u2")[:]=np.array([0,0,0xc000,0x3000],np.uint16)
                else:
                    for off in (joint.SCALES.get(kind) or joint._EXTRA_SCALES[kind]):
                        j = off%size
                        raw[...,j:j+2].view("<f2")[:] = .01
                    if kind=="Q4_K":
                        raw[...,16:]=0x22
                base = self.decode(joint.Packed(raw,q[kind],(4,256),width))
                source = base.mul(1.03).view(2,2,256).numpy()
                original = raw.copy()
                with patch.object(joint.codec, "encode", return_value=raw[:2].copy()):
                    edits, info = self.propose(raw,kind,source,torch.eye(256))
                self.assertEqual(info["scale_steps"],2)
                self.assertEqual(info["changed_codes"],0)
                self.assertTrue(edits)
                self.assertTrue(np.array_equal(original,raw))
                self.assertTrue(all(v.nbytes==raw[0].nbytes for v in edits.values()))
                out = raw.copy()
                for i,v in edits.items():
                    out[i] = v.reshape(raw[i].shape)
                improved = self.decode(joint.Packed(out,q[kind],(4,256),width))
                self.assertTrue(((improved-base*1.03).square().sum(1) < (base-base*1.03).square().sum(1)).all())

    def test_validation_can_veto_and_patches_are_bounded(self):
        raw = np.ones((64,8,34),dtype=np.uint8)
        raw[:,:,:2].view("<f2")[:]=1.
        source = np.full((64,256),1.05,np.float32)
        edits, _ = self.propose(raw,"Q8_0",source,torch.zeros((1,256)))
        self.assertIsNone(edits)
        with patch.object(joint, "_MAX_PATCH", 272*5):
            edits, _ = self.propose(raw,"Q8_0",source,torch.ones((1,256)))
        self.assertEqual(len(edits),5)
        self.assertTrue(all(v.flags.owndata for v in edits.values()))

    def test_codes_capped_independently_per_expert(self):
        q = self.gguf.GGMLQuantizationType
        for fmt in ("IQ2_S","IQ3_S"):
            count=128
            size = self.gguf.GGML_QUANT_SIZES[q[fmt]][1]
            raw = np.zeros((count,1,size),dtype=np.uint8)
            raw[:,:,:2].view("<f2")[:] = .1
            new = raw.copy()
            new[...,2:(34 if fmt=="IQ2_S" else 66)]=127
            source = self.decode(joint.Packed(new,q[fmt],(count,256),256)).view(2,64,256)
            with patch.object(joint.codec,"encode",return_value=new[:64].copy()):
                edits, info = self.propose(raw,fmt,source.numpy(),torch.eye(256))
            self.assertGreater(info["changed_codes"],0)
            combined = raw.copy()
            for i,v in edits.items():
                combined[i]=v
            ids = lambda data: read_ids(data.reshape(-1,size),fmt)
            delta = (ids(raw)!=ids(combined)).reshape(2,-1)
            self.assertEqual(int(delta.sum()),info["changed_codes"])
            self.assertTrue((delta.mean(1)<=.02).all())
