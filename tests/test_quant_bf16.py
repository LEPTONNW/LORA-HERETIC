# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic checks for the immutable teacher path; never open model weights."""
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from heretic import bf16_codec, quant_bf16, quant_block, quant_high
from heretic.layer_stream import Entry
from heretic.quant_kl import ModelKL
from heretic.quant_pipeline import Transfers
from heretic.quant_report import _Weights


LOCAL = "self_attn.q_proj.weight"
KEY = "model.language_model.layers.0."+LOCAL


@contextmanager
def matrix():
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"fixture.bin"
        x = torch.arange(32, dtype=torch.float32).view(4, 8).bfloat16()
        path.write_bytes(b"header"+x.view(torch.uint8).numpy().tobytes()*2)
        entry = Entry(path, 6, x.nbytes, tuple(x.shape), "BF16")
        yield NS(signature="A", entries={KEY:entry}), x


class CacheTests(TestCase):
    def test_only_immutable_bf16_and_disjoint_sources(self):
        class PackedPair(Entry):
            pass

        calls = []

        def read(identity, load, device, *, upload, nbytes):
            calls.append(identity)
            result = load()
            self.assertEqual(nbytes, result.nbytes)
            return result

        with matrix() as (store, expected):
            cache = NS(enabled=lambda:True, read_weight=read)
            with patch.dict(sys.modules, {"heretic.bf16_cache":cache}):
                def get(device="cuda:0", **kw):
                    return quant_bf16.cached_matrix(store, KEY, device, **kw)

                orig = store.entries[KEY]
                self.assertTrue(torch.equal(expected, get()))
                self.assertTrue(torch.equal(get(mapped=lambda _:expected), expected))
                self.assertEqual(calls[0], calls[1])
                store.signature = "B"
                get()
                store.entries[KEY] = replace(orig, offset=orig.offset+orig.length)
                get()
                store.entries[KEY] = replace(orig, shape=(8,4))
                get()
                self.assertEqual(len(set(calls)), 4)
                self.assertIsNone(get(safe=True))
                self.assertIsNone(get("cpu"))
                store.entries[KEY] = replace(orig, dtype="F16")
                self.assertIsNone(get())
                store.entries[KEY] = PackedPair(orig.file,orig.offset,orig.length,orig.shape,orig.dtype)
                self.assertIsNone(get())
                self.assertEqual(len(calls), 5)

    def test_kl_and_refine_route_the_correct_teacher_and_bypass_students(self):
        with matrix() as (store, expected):
            d = NS(paths=lambda _: {LOCAL:KEY}, hdr={KEY:{"shape":expected.shape}},
                   store=store, read=MagicMock(return_value=expected), bf=torch.bfloat16)
            obj = object.__new__(ModelKL)
            obj.device, obj.safe = torch.device("cpu"), False
            obj.reader = NS(store=store)
            with (patch.dict(sys.modules, dense31=d),
                  patch.object(quant_bf16,"cached_matrix",return_value=expected) as get):
                upload = MagicMock()
                teacher, _ = obj.read_layer(0, (), teacher=True, upload=upload)
                self.assertIs(teacher[LOCAL], expected)
                get.assert_called_once_with(store,KEY,obj.device,upload=upload,mapped=None)
                d.read.assert_not_called()
                obj.reader = NS(store=NS(signature="mapped"),mapped=MagicMock(return_value=expected))
                obj.read_layer(0, (), teacher=True)
                get.assert_called_with(obj.reader.store,KEY,obj.device,upload=None,mapped=obj.reader.mapped)
                obj.safe = True
                obj.read_layer(0, (), teacher=True)
                obj.reader.mapped.assert_called_once_with(KEY)
                self.assertEqual(get.call_count,2)
                obj.safe = False
                obj.reader.tensors = {KEY:NS(n_elements=expected.numel(),data=None,tensor_type=None)}
                obj.reader.names, obj.keys = {KEY:KEY}, {}
                with patch("heretic.quant_repair._unpack",return_value=expected):
                    obj.read_layer(0, ())
                self.assertEqual(get.call_count,2)

    def test_joint_uses_only_teacher(self):
        with matrix() as (store, expected):
            d = NS(paths=lambda _: {LOCAL:KEY}, bf=torch.bfloat16)
            reader = NS(store=store,pair=MagicMock(return_value=(None, expected)))
            args = (reader,None,0,None,None,None,torch.device("cpu"),1)
            with (patch.dict(sys.modules,dense31=d),
                  patch.object(quant_block,"_context",return_value=(None,None)),
                  patch.object(quant_bf16,"cached_matrix",return_value=expected) as get):
                self.assertTrue(torch.equal(quant_high._layer(*args,True)[2]["q"],expected))
                quant_high._layer(*args,False)
                get.assert_called_once()
                reader.pair.assert_called_once_with(KEY,0,measure=False,student_only=True)

    def test_fast_report_keeps_source_bytes_and_measurement_order(self):
        with matrix() as (store, expected):
            w = object.__new__(_Weights)
            kind = NS(name="F32")
            payload = (expected.float()+.125).numpy()
            tensor = NS(tensor_type=kind,data=payload,n_elements=expected.numel(),n_bytes=payload.nbytes)
            w.store, w.names, w.tensors = store, {KEY:KEY}, {KEY:tensor}
            w.device = torch.device("cpu")
            w.sums = np.zeros((61,4))
            d = NS(gguf=NS(GGML_QUANT_SIZES=MagicMock()))
            d.gguf.GGML_QUANT_SIZES.__getitem__.return_value = (1,4)
            with patch.dict(sys.modules,dense31=d):
                w.begin()
                w.safe = True
                before = w.pair(KEY,0)
                sums = w.acc.clone()
                w.begin()
                w.safe = False
                with patch.object(quant_bf16,"cached_matrix",
                                  side_effect=lambda store,key,dev,mapped:mapped(key).clone()) as get:
                    with patch.object(Entry,"reader",side_effect=AssertionError):
                        after = w.pair(KEY,0)
                    self.assertTrue(torch.equal(sums, w.acc))
                    for x, y in zip(before,after,strict=True):
                        self.assertTrue(torch.equal(x.view(torch.uint16),y.view(torch.uint16)))
                    w.pair(KEY,0,measure=False,student_only=True)
                    w.pair(KEY,0,rows=(1,1))
                    get.assert_called_once()

    def test_pinned_ring_reuses_a_slot_only_after_the_copy_event(self):
        # Simulate DMA with two CPU buffers, no CUDA device or native compiler required.
        values = torch.arange(24,dtype=torch.uint8)
        parts = ((0, 3, 0, 6), (3, 3, 6, 6), (6, 2, 12, 4), (8, 4, 16, 8))
        item = bf16_codec.Packed(values, torch.Size([3,4]), parts)
        pipe = Transfers(torch.device("cpu"),1,tile=6)
        pipe.pool, pipe.copy = object(), MagicMock()
        pipe.slots = [torch.empty(6,dtype=torch.uint8) for _ in range(2)]
        pipe.busy, pipe.index = [None,None], 0
        seen = []

        def restore(part, dst, *, staged=None):
            buf = part.data if staged is None else staged
            self.assertTrue(torch.equal(buf, part.data))
            seen.append(staged is not None)
            dst.view(torch.uint8).copy_(buf)

        with patch.object(bf16_codec,"restore_into",side_effect=restore):
            output = pipe.upload_packed(item)
        self.assertEqual(output.shape, item.shape)
        self.assertTrue(torch.equal(output.view(torch.uint8).flatten(), values))
        self.assertEqual(seen, [True,True,True,False])
        pipe.copy.record_event.return_value.synchronize.assert_called_once()
