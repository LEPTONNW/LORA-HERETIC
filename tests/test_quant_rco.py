# SPDX-License-Identifier: AGPL-3.0-or-later
import itertools
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from heretic import quant_kl as kl, quant_rco as rco, quant_resume as resume


class RcoTests(TestCase):
    def test_exact_binary_budget(self):
        sizes = [(8,11), (9,4), (11,8), (4,9)]
        dp = kl.ByteDP(sizes)
        costs = torch.tensor(sizes)
        for seed in range(20):
            values = torch.randn(4, 2, generator=torch.Generator().manual_seed(seed))
            choice = dp(values)
            actual = float(values[range(4), choice].sum())
            expected = min(float(values[range(4),list(c)].sum()) for c in itertools.product(range(2),repeat=4)
                           if costs[range(4),list(c)].sum() == costs[:,0].sum())
            self.assertEqual(actual, expected)

    def test_paper_update(self):
        costs = torch.tensor([[1., 3.],[5., 2.]],dtype=torch.float64)
        allowed = torch.ones_like(costs, dtype=torch.bool)
        x = rco.retract(torch.zeros_like(costs), costs, 5., allowed)
        g = torch.tensor([[.3, .7],[-.2, .4]],dtype=x.dtype)
        m, v = torch.zeros_like(costs), torch.zeros_like(costs)
        y, (m, v) = rco.update(x,g,(m,v),costs,5.,allowed,1,.15)
        tangent = rco.transport(g,x,costs)
        ref = rco.retract(x-.15*tangent/(tangent.abs()+1e-8),costs,5.,allowed)
        torch.testing.assert_close(y,ref)
        torch.testing.assert_close(v,.001*tangent.square())
        torch.testing.assert_close(m,rco.transport(tangent*.1,ref,costs))
        self.assertAlmostEqual(float((y.softmax(1)*costs).sum()),5.,places=8)

    def test_streamed_kl_and_reverse_replay_equal_full_autograd(self):
        torch.manual_seed(31)
        model = object.__new__(kl.ModelKL)
        model.device = torch.device("cpu")
        model.norm = torch.nn.LayerNorm(7)
        model.x = torch.randn(2,6,7)
        model.used = torch.rand(2,6) > .3
        model.first = 0
        model.cfg = SimpleNamespace(num_hidden_layers=3)
        model.cap = 2.4
        model.head = torch.randn(19,7)
        model.ref = torch.randn(int(model.used.sum()),19).log_softmax(-1)
        matrices = torch.randn(3,2,7,7)*.15
        def layer(index, x, gates):
            w = matrices[index,0]
            if index != 1:
                w = torch.lerp(w, matrices[index,1], gates[index//2])
            return x + torch.tanh(x @ w)
        model.layer = layer
        y = model.x
        g = torch.tensor([0.,1.],requires_grad=True)
        for i in range(3):
            y = layer(i,y,g)
        hidden = model.norm(y[model.used])
        z = kl._logits(hidden, model.head, model.cap)
        loss = torch.nn.functional.kl_div(z.log_softmax(-1),model.ref,log_target=True,reduction="batchmean")
        grad, partial = torch.autograd.grad(loss,(g,hidden))
        _, streamed = kl.kl_adjoint(hidden,model.head,model.cap,model.ref,chunk=4)
        actual, backward = model([0,1])
        self.assertAlmostEqual(float(loss.detach()),actual,places=5)
        torch.testing.assert_close(streamed, partial)
        torch.testing.assert_close(backward, grad)

    def test_resume_kl_after_interrupt(self):
        dp = kl.ByteDP([(10_000_000,15_000_000),(15_000_000,10_000_000)]*3)
        calls = []
        def objective(choice):
            calls.append(list(choice))
            return .2, torch.tensor([1.,1.,1.,1.,-1.,-1.])
        full = []
        expected, _ = kl.optimize(dp,objective,None,full.append,math.inf,steps=5)
        reference = list(calls)
        calls.clear()
        saved = []
        def cancel(state):
            saved.append(state)
            if len(saved)==2:
                raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            kl.optimize(dp,objective,None,cancel,math.inf,steps=5)
        actual, _ = kl.optimize(dp,objective,saved[-1],saved.append,math.inf,steps=5)
        self.assertEqual(len(calls), 10)
        self.assertEqual(calls,reference)
        self.assertEqual(actual.tolist(),expected.tolist())
        for key in ("m","v","logits"):
            self.assertEqual(saved[-1][key],full[-1][key])

    def test_job_encoder_and_replace_protection(self):
        with TemporaryDirectory() as tmp, patch.object(resume,"HOME", Path(tmp).resolve()/"jobs"):
            args = ["--quality","high","--replace-approved","id","receipt","file"]
            ident = ("models","IQ2_S_M","file","sig","tok",Path(tmp),"alloc","id")
            tuning = SimpleNamespace(resume_encoder=True)
            plan = {"plan":{"m":"IQ2_S"}}
            with self.assertRaises(KeyboardInterrupt), resume.session(args):
                job = resume.active
                job.bind(*ident)
                job.save("encode", encoding=["a","trial"])
                with job.path("a.part").open("w+b") as f:
                    _, commit = resume.encoder_progress(f,plan,tuning)
                    f.write(b"finished")
                    commit(2,{})
                    f.write(b"incomplete")
                raise KeyboardInterrupt
            self.assertTrue(resume.pending()[0]["replace"])
            with self.assertRaises(ValueError), resume.session(["--resume",job.key]):
                pass
            with resume.session(["--resume-replace",job.key]) as restored:
                self.assertEqual(restored,args)
                job = resume.active
                with self.assertRaises(ValueError):
                    job.bind(*ident[:-1],"different")
                job.bind(*ident)
                with job.path("a.part").open("r+b") as f:
                    previous, _ = resume.encoder_progress(f,plan,tuning)
                    self.assertEqual(previous["count"], 2)
                    self.assertEqual(f.read(),b"finished")
            self.assertFalse(resume.pending())
            self.assertEqual(os.stat(job.path("a.part")).st_size,0)
