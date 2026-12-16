# SPDX-License-Identifier: AGPL-3.0-or-later
"""RCO scheduling and exact allocation on synthetic data without model access."""
import math
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch

from heretic import quant_kl as kl, quant_pipeline as pipe, quant_sampling as dynamic
from heretic.quant_groups import GroupDP
from heretic.quant_rco import sample


class DrawTests(TestCase):
    def setUp(self):
        costs = [[10,14,16],[11,13,15],[14,11,12],[10,12,16]]*2
        self.dp = GroupDP(["a"]*4+["b"]*4,costs,seed=[0,2,1,1]*2,
                          allowed=[[True,False,True],[True]*3,[True]*3,[True]*3]*2)

    def test_batched_dp_and_ste_agree_with_loop(self):
        rng = torch.Generator().manual_seed(219)
        x = self.dp.retract(torch.zeros_like(self.dp.costs)).requires_grad_(True)
        choices, values = dynamic.grouped_samples(x,.72,self.dp,rng,32)
        weights = torch.arange(values.numel()).reshape_as(values)
        g, = torch.autograd.grad((values*weights).sum()/len(choices),x)
        rng.manual_seed(219)
        for j in range(len(choices)):
            c,z = sample(x,.72,self.dp,rng)
            np.testing.assert_array_equal(c,choices[j])
            torch.testing.assert_close(z,values[j])
            ((z*weights[j]).sum()/len(choices)).backward()
        torch.testing.assert_close(g,x.grad)
        ties = torch.zeros((3,*x.shape),dtype=x.dtype)
        np.testing.assert_array_equal(self.dp.batch(ties),np.stack([self.dp(t) for t in ties]))

    def test_sampling_policy_preserves_older_high_plus_runs(self):
        for mode,limit in dynamic.LIMITS.items():
            state = {"args": ["--quality", mode]}
            if mode == "high_plus":
                state["args"].extend(["--gsq-percent", "5"])
            self.assertIsNone(dynamic.checkpoint_limit(state))
            state["rco_sampling"] = "adaptive-draws-v1"
            self.assertEqual(dynamic.checkpoint_limit(state),min(limit,16))
            state["rco_sampling"] = dynamic.VERSION
            self.assertEqual(dynamic.checkpoint_limit(state),limit)
        with self.assertRaises(ValueError):
            dynamic.checkpoint_limit({"rco_sampling": dynamic.VERSION})

    def test_limits_and_resource_pressure(self):
        self.assertEqual(dynamic.disagreement([[1,0],[1,1]]),.5)
        # One outlier among 16 draws should not keep all 16 slots busy.
        self.assertEqual(dynamic.disagreement([[0]]*15+[[1]]),.125)
        for mode,limit in [("balanced",8),("high",16),("high_plus",32)]:
            self.assertEqual(dynamic.LIMITS[mode],limit)
            n = 2
            with patch.object(dynamic,"host_room",return_value=8*dynamic.GIB):
                for _ in range(4):
                    n = dynamic.proxy_count(self.dp,limit,n,.45)
                self.assertEqual(n,limit)
                self.assertEqual(dynamic.proxy_count(self.dp,limit,n,0.),2)
            with patch.object(dynamic,"host_room",return_value=0):
                self.assertEqual(dynamic.proxy_count(self.dp,limit,n,.7),2)
        gib = dynamic.GIB
        self.assertEqual(dynamic.capacity(6*gib,23*gib,10*gib,gib),(1,False))
        self.assertEqual(dynamic.capacity(16*gib,23*gib,10*gib,gib),(1,True))
        self.assertEqual(dynamic.capacity(26*gib,19*gib,10*gib,gib),(2,True))
        self.assertEqual(dynamic.capacity(128*gib,8*gib,10*gib,gib),(1,False))
        self.assertEqual(dynamic.capacity(512*gib,192*gib,10*gib,gib,limit=32),(32,True))

    def test_sequential_retry_uses_identical_choices(self):
        class Model:
            device = torch.device("cpu")
            safe = False
            def __call__(self,c):
                return tuple(c)
        a,b = [0,1],[1,0]
        model = Model()
        with patch.object(pipe,"evaluate",side_effect=torch.cuda.OutOfMemoryError("oom")) as call:
            values,meta = pipe.run_draws(model,[a,b,a],2,True)
            self.assertEqual(call.call_count,1)
        self.assertEqual(values,[tuple(a),tuple(b),tuple(a)])
        self.assertEqual((meta["unique_draws"],meta["parallel"],meta["retry"]),(2,1,True))
        self.assertTrue(model.safe)
        with patch.object(pipe,"evaluate",side_effect=RuntimeError("decoder bug")):
            with self.assertRaisesRegex(RuntimeError,"decoder bug"):
                pipe.run_draws(model,[a,b],2,True)

    def test_kl_rate_guard_and_dynamic_resume(self):
        for limit in (16,32):
            with self.subTest(limit=limit):
                self._check_kl_resume(limit)

    def _check_kl_resume(self,limit):
        class Model:
            def capacity(self,limit):
                return 8,True
            def __call__(self,c):
                return .25,torch.tensor(c,dtype=torch.double)*.5
        def measured(model,choices,width,prefetch):
            return ([model(c) for c in choices],
                    dict(parallel=width,retry=False,unique_draws=len(choices),prefetch=prefetch))
        dp = kl.ByteDP([(10_000_000,15_000_000),(15_000_000,10_000_000)]*7)
        model = Model()
        full, replay = [],[]
        def run(saved,records,seeds):
            def capture(leaf,temp,solver,rng):
                seeds.append(rng.initial_seed())
                return sample(leaf,temp,solver,rng)
            start = len(saved["history"]) if saved else 0
            ticks = []
            # Monotonic is also queried by the soft deadline on noninitial steps.
            for i in range(start,7):
                if i:
                    ticks.append(100*i)
                ticks.extend([100*i,100*i,100*i+(20 if not i else 3),100*i+21])
            timer = NS(monotonic=iter(ticks).__next__)
            with (patch.object(kl,"time",timer),patch.object(pipe,"run_draws",side_effect=measured),
                  patch.object(kl,"sample",side_effect=capture),
                  patch.object(dynamic,"disagreement",return_value=.4)):
                return kl.optimize(dp,model,saved,lambda d:records.append(deepcopy(d)),
                                   math.inf,steps=7,draw_limit=limit)
        seeds, resumed_seeds = [], []
        expected,h = run(None,full,seeds)
        actual,h2 = run(full[2],replay,resumed_seeds)
        self.assertEqual([r["draws"] for r in h],[2,2,4,8,16,limit,limit])
        self.assertEqual(len(seeds),len(set(seeds)))
        self.assertEqual(resumed_seeds,seeds[8:])
        self.assertEqual(h[-1]["parallel"],8)
        self.assertEqual(h,h2)
        np.testing.assert_array_equal(actual,expected)
        self.assertEqual(full[-1],replay[-1])
        self.assertEqual(dynamic.plan_step(h,limit,1),2)
        self.assertEqual(dynamic.plan_step([h[0],dict(h[1],draw_seconds=22.)],limit,2),2)

    @skipUnless(torch.cuda.is_available(), "CUDA lookahead needs a GPU")
    def test_pinned_ring_orders_copies_on_independent_lanes(self):
        device = torch.device("cuda:0")
        out = []
        with pipe.Transfers(device,2,tile=1024) as p:
            def load(i,upload):
                return upload(torch.arange(8192,dtype=torch.float32)+i)
            for i,t in p.layers(range(4),load):
                for j in range(2):
                    with p.lane(j):
                        out.append((t+j).sum())
                p.join()
        for k,got in enumerate(out):
            self.assertEqual(float(got),float((torch.arange(8192,dtype=torch.float32)+k//2+k%2).sum()))
