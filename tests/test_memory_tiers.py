# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic allocation tests only. No user models, prompts or checkpoints."""
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from heretic import memory_tiers, quant_bench as bench, quant_capture as cap
from heretic import quant_pipeline as pipe, quant_refine as refine, quant_scale as scale
from heretic.layer_cache import LayerWeightCache
from heretic.layer_capture import _HiddenStates
from heretic.quant_memory import Budget
from heretic.quant_sampling import device_room, GIB, MIB

CUDA = torch.device("cuda:0")


def fake_cache():
    cache = object.__new__(LayerWeightCache)
    cache.device = CUDA
    cache.config = NS(vram_limit_mib=None)
    cache.safe_mode = False
    cache.gpu, cache.ram = {}, {}
    cache.vram_room = lambda: 80*GIB
    cache.ram_room = lambda: 0
    return cache


class PlanTests(TestCase):
    def test_32gb_host_96gb_gpu_full_capture_without_ssd(self):
        # Exercise the production shape and allocator limits without allocating
        # 41 GiB on the test machine. The host has only 2 GiB physically free.
        budget = Budget(96*GIB, 6*GIB, 2*GIB, 96*GIB)
        with (patch("heretic.quant_memory._snapshot", return_value=budget),
              patch.object(torch.cuda, "memory_allocated", return_value=2*GIB),
              patch("psutil.virtual_memory", return_value=NS(total=32*GIB, available=2*GIB)),
              patch.object(torch, "empty", side_effect=lambda shape, **kw: range(shape[0])) as alloc,
              patch.object(cap.tempfile, "TemporaryFile", side_effect=AssertionError),
              cap.streams(None, 4008, 5376, 4, CUDA) as parts):
            self.assertEqual([(i,len(x)) for i,x in parts], [(0,4008)])
            alloc.assert_called_once_with((4008,1024,5376), dtype=torch.bfloat16, device=CUDA)

    def test_96gb_external_usage_and_process_limit(self):
        # 96 GiB total, 8 GiB external, 4 GiB live, 64 GiB per-process cap.
        budget = Budget(96*GIB, 8*GIB, 6*GIB, 64*GIB)
        with (patch("heretic.quant_memory._snapshot", return_value=budget),
              patch.object(torch.cuda, "memory_allocated", return_value=4*GIB)):
            room = device_room(CUDA)
            self.assertEqual(room, 60*GIB-512*MIB)
            self.assertGreater(room-8*GIB, 4008*1024*5376*2)
        # A smaller per-process cap must win even on the same GPU.
        with (patch("heretic.quant_memory._snapshot", return_value=Budget(96*GIB, 0, 0, 4*GIB)),
              patch.object(torch.cuda, "memory_allocated", return_value=4*GIB)):
            self.assertEqual(device_room(CUDA), 0)

    def test_oom_shrinks_on_batch_boundaries_only(self):
        calls = []
        def make(n):
            calls.append(n)
            if n > 4:
                raise torch.cuda.OutOfMemoryError()
            return torch.zeros(n)
        self.assertEqual(len(memory_tiers.allocate_rows(18, 4, make)), 4)
        self.assertEqual(calls, [18,8,4])
        with self.assertRaisesRegex(RuntimeError,"negative"):
            memory_tiers.try_buffer(lambda: torch.empty(-1))

    def test_reserve_and_disabled_cache(self):
        cache = fake_cache()
        self.assertEqual(cache.spare_vram(reserved=75*GIB), GIB)
        cache.safe_mode = True
        self.assertEqual(cache.spare_vram(reserved=75*GIB), 0)
        cache.config.vram_limit_mib = 1
        self.assertEqual(cache.spare_vram(activations=MIB), 0)
        cache.config.vram_limit_mib = 0
        self.assertEqual(cache.spare_vram(), 0)

    def test_cpu_disk_roundtrip_on_tiny_host(self):
        cache = fake_cache()
        cache.device = torch.device("cpu")
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            states = _HiddenStates(GIB, tmp, stack, cache)
            x = torch.arange(8).bfloat16()
            states.put(0, x)
            self.assertIsNotNone(states.file)
            states.put(0, x+1)
            self.assertTrue(torch.equal(states.get(0, "cpu"), x+1))


@skipUnless(torch.cuda.is_available(), "requires CUDA")
class DeviceTests(TestCase):
    def test_ara_states_and_promote_before_evict(self):
        cache = fake_cache()
        x = torch.arange(128, device=CUDA).bfloat16()
        cache.ram["weight"] = x.cpu()
        cache._relieve_host(x.nbytes, 0)
        self.assertFalse(cache.ram)
        self.assertTrue(torch.equal(x, cache.gpu["weight"]))
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            states = _HiddenStates(0, tmp, stack, cache)
            states.put(0, x)
            self.assertIsNone(states.file)
            self.assertTrue(states.locations[0].is_cuda)
            states.put(0, x+1)
            self.assertTrue(torch.equal(states.get(0, CUDA), x+1))
            cache.config.vram_limit_mib = 0
            states.put(1, x)
            self.assertIsNotNone(states.file)
            self.assertTrue(torch.equal(states.get(1, CUDA), x))

    def test_capture_full_gpu_and_three_tiers(self):
        row = 16*32*2
        with (TemporaryDirectory() as tmp, patch.object(cap,"LENGTH",16),
              patch.object(cap.disk_guard,"check"),
              patch.object(cap.shutil,"disk_usage",return_value=NS(free=100*GIB)),
              patch.object(cap,"host_room",return_value=0),
              patch.object(cap,"device_room",return_value=76*GIB)):
            with cap.streams(Path(tmp),6,32,2,CUDA) as parts:
                self.assertEqual(len(parts),1)
                self.assertTrue(parts[0][1].is_cuda)
                self.assertEqual(len(parts[0][1]),6)
                cap.shutil.disk_usage.assert_not_called()
            with (patch.object(cap,"host_room",return_value=4*GIB+3*row),
                  patch.object(cap,"device_room",return_value=8*GIB+3*row),
                  cap.streams(Path(tmp),6,32,2,CUDA) as parts):
                self.assertEqual([(i,len(t),t.is_cuda) for i,t in parts],
                                 [(0,2,True),(2,2,False),(4,2,False)])
                for i,t in parts:
                    t.fill_(i)
                self.assertEqual([float(t.sum()) for _,t in parts], [0,2048,4096])
                del t, parts

    def test_capture_embedding_reads_in_bounded_slices(self):
        from heretic.layer_stream import Entry
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"embedding.bin"
            data = torch.randn(80, 128).bfloat16()
            path.write_bytes(data.view(torch.uint8).numpy().tobytes())
            entry = Entry(path,0,data.nbytes,tuple(data.shape),"BF16")
            d = NS(pre="", bf=data.dtype, store=NS(entries={"embed_tokens.weight":entry}))
            ids = torch.arange(16).reshape(4,4)
            parts = [(0,torch.empty(2,4,128,dtype=data.dtype,device=CUDA)),
                     (2,torch.empty(2,4,128,dtype=data.dtype))]
            with patch.object(cap,"device_room",return_value=70*GIB):
                cap._embed(d,parts,ids,128,CUDA)
            expected = data[ids] * torch.tensor(128**.5,dtype=data.dtype)
            self.assertTrue(torch.equal(torch.cat([v.cpu() for _,v in parts]),expected))

    def test_bench_safe_device_or_failed_allocation(self):
        with (patch.object(bench,"device_room",return_value=60*GIB),
              patch.object(bench,"host_room",return_value=0),
              bench._storage(None,12,16,CUDA,torch.bfloat16,True) as states):
            self.assertTrue(states.is_cuda)
        empty = torch.empty
        def failed(*args, **kwargs):
            if kwargs.get("device")==CUDA:
                raise torch.cuda.OutOfMemoryError()
            return empty(*args,**kwargs)
        with (patch.object(bench,"device_room",return_value=65*GIB),
              patch.object(bench,"host_room",return_value=2*GIB),
              patch.object(torch,"empty",side_effect=failed),
              bench._storage(None,12,16,CUDA,torch.bfloat16,False) as states):
            self.assertFalse(states.is_cuda)

    def test_paged_head_gpu_and_fallback(self):
        reader = object.__new__(refine._PagedWeights)
        x = torch.randn(4123,32).bfloat16()
        reader.store = NS(entries={"a":NS(shape=x.shape)})
        reader.pair = lambda key,i,rows,**kw: (None,x[rows[0]:sum(rows)])
        with (patch.dict(sys.modules,dense31=NS(dev=CUDA)),
              patch.object(refine,"device_room",side_effect=[70*GIB, 0])):
            saved = reader.paged_head("a",False)
            self.assertTrue(saved.is_cuda)
            paged = reader.paged_head("a",False)
            indices = torch.tensor([2,7,4100])
            self.assertTrue(torch.equal(saved[indices].cpu(),paged[indices]))
            self.assertTrue(torch.equal(saved.cpu(),x))

    def test_mixed_residuals_reverse_order(self):
        with TemporaryDirectory() as tmp:
            data = torch.arange(128,device=CUDA).bfloat16()
            tiers = set()
            path = Path(tmp)/"history.bin"
            hist = scale.ResidualHistory(data.nbytes,data.nbytes,path,tiers)
            for i in range(3):
                hist[i] = data+i
            self.assertEqual(tiers,{"vram","ram","ssd"})
            self.assertEqual(path.stat().st_size,data.nbytes)
            for i in reversed(range(3)):
                value = hist.pop(i)
                self.assertEqual(value.is_cuda,i==0)
                self.assertTrue(torch.equal(value.to(CUDA),data+i))

    def test_kl_all_gpu_matches_disk_and_prefetch(self):
        from test_quant_scale import decoder
        with decoder() as (model,shapes), TemporaryDirectory() as tmp:
            d = sys.modules["dense31"]
            read = d.read
            d.read = lambda k,device=CUDA: read(k).to(device)
            d.dev = CUDA
            model.device = CUDA
            model.rope.to(CUDA)
            model.norm.to(CUDA)
            model.head = model.head.to(CUDA)
            model.source_head = model.source_head.to(CUDA)
            model.spill_file = Path(tmp)/"test.bin"
            params = {}
            for i,name,shape in shapes:
                params.setdefault(i,{})[name] = torch.ones(shape)
            indices = [0,1]
            teacher = model.teacher_logits(indices,prefetch=False,width=1,notify=lambda *a:None)
            with (patch.object(scale,"host_room",return_value=0),
                  patch.object(scale,"device_room",return_value=70*GIB),
                  patch.object(model,"prefetch_ok",return_value=True)):
                report = scale.train_step(model,indices,teacher,params,4)
                self.assertEqual(report["residuals"],"vram")
                self.assertTrue(report["prefetch"])
                self.assertFalse(model.spill_file.exists())
            loss, grads = scale.gradients(model,indices,teacher,params,prefetch=False,width=2,
                                          storage=(0,0,model.spill_file,set()))
            self.assertEqual(report["kl"],loss)
            for i,layer in params.items():
                for name,value in layer.items():
                    torch.testing.assert_close(value.grad.cpu(),grads[i][name],atol=0,rtol=0)
            model.prepare_batch(indices)
            with patch.object(pipe,"device_room",return_value=70*GIB):
                self.assertGreater(pipe.resident_layers(model,2),2)
                vram = pipe.evaluate(model,[[],[]],check_memory=False)
                serial = model([])
            with patch.object(pipe,"device_room",return_value=0):
                ram = pipe.evaluate(model,[[],[]],check_memory=False)
                self.assertEqual(model([])[0],serial[0])
            self.assertEqual([r[0] for r in vram],[r[0] for r in ram])
