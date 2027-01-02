# SPDX-License-Identifier: AGPL-3.0-or-later
"""Qwen4 W4A16 teacher/student passes. Only one decoder page needs VRAM."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import MethodType

import torch
from torch.nn import functional as F

from . import disk_guard, quant_resume, qwen4_hessian as local
from .quant_portable_bench import _weights
from .qwen4_stream import forward_layer


class _ScaleGrad(torch.autograd.Function):
    """The decoded BF16 projection already includes its gain; only add the adjoint."""

    @staticmethod
    def forward(ctx, y, slope):
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, delta):
        y, = ctx.saved_tensors
        return delta, (delta.float()*y.float()).sum()


_scale_grad = _ScaleGrad.apply


def _moe(module, hidden_states, top_k_index, top_k_weights, *, grams=None, gains=None):
    """Match the order of observed_forward, including ignored sentinel expert IDs."""
    x = hidden_states
    out = torch.zeros_like(x)
    routes = top_k_index.T.contiguous().flatten()
    order = routes.argsort(stable=True)
    slots = order // len(x)
    rows = order % len(x)
    routing = top_k_weights[rows, slots, None]
    counts = torch.bincount(routes, minlength=module.num_experts).tolist()
    # Same per-projection derivative, but avoid hundreds of scalar divs and
    # select/scatter adjoints. Keep all GEMMs and accumulation in expert order.
    slopes = None
    if gains is not None:
        fixed = gains.detach()
        slopes = tuple(row.unbind() for row in ((gains-fixed)/fixed).unbind())
    for j, (ids, w) in enumerate(zip(rows.split(counts), routing.split(counts))):
        if j >= module.num_experts or not ids.numel():
            continue
        a = x[ids]
        gate, up = F.linear(a, module.gate_up_proj[j]).chunk(2,-1)
        if slopes is not None:
            gate = _scale_grad(gate, slopes[0][j])
            up = _scale_grad(up, slopes[1][j])
        z = module.act_fn(gate) * up
        if grams is not None:
            local.accumulate_(grams[0][j], a)
            local.accumulate_(grams[1][j], z)
        down = F.linear(z, module.down_proj[j])
        if slopes is not None:
            down = _scale_grad(down, slopes[2][j])
        out.index_add_(0, ids, (down*w).to(out.dtype))
    return out


def rank_loss(p, q):
    """Keep the teacher's winner ahead of its near rivals and the student's winner."""
    top = p.topk(min(4,p.shape[-1]),dim=-1)
    winner = top.indices[:, :1]
    extra = q.detach().argmax(-1,keepdim=True)
    extra = torch.where((top.indices==extra).any(-1,keepdim=True),winner,extra)
    rivals = torch.cat((top.indices[:, 1:],extra),dim=1)
    gap = top.values[:, :1] - p.gather(1,rivals)
    diff = q.gather(1,winner) - q.gather(1,rivals)
    valid = (gap>0) & torch.isfinite(gap)
    shortfall = torch.where(valid, gap.clamp_max(.5)-diff, 0.).relu()
    return F.smooth_l1_loss(shortfall,torch.zeros_like(shortfall),reduction="sum")


def _logits_kl(runtime, head, ref, prediction, total, rank_weight=0.):
    """Full-vocabulary KL(target || student) and its VJP, bounded vocabulary tiles."""
    delta = torch.empty_like(prediction)
    loss = torch.zeros((), device=ref.device, dtype=torch.float64)
    n = max(1, (12 << 20) // len(head))
    for off in range(0, len(ref), n):
        sl = slice(off, off+n)
        p = runtime.project(ref[sl],weight=head).float().log_softmax(-1)
        with torch.enable_grad():
            tile = prediction[sl].detach().requires_grad_(True)
            q = runtime.project(tile,weight=head).float().log_softmax(-1)
            value = (p.exp()*(p-q).masked_fill(p.isneginf(), 0)).sum()/total
            objective = value
            if rank_weight:
                objective = objective + rank_weight*rank_loss(p,q)/total
            delta[sl], = torch.autograd.grad(objective, tile)
        loss.add_(value.detach())
    if not torch.isfinite(loss) or not torch.isfinite(delta).all():
        raise ValueError("Invalid W4A16 KL loss or gradients")
    return float(loss), delta


class Graph:
    def __init__(self, runtime, experts, job, ple_scale):
        self.rt, self.experts, self.job = runtime, experts, job
        self.ple_scale = float(ple_scale)
        self.device = runtime.device
        self.pipeline = None
        self.rank_weight = 0.
        self.shape = experts.shape
        if len(runtime.blocks) != self.shape.layers:
            raise ValueError("Wrong number of Qwen4 decoder blocks")

    @contextmanager
    def accelerate(self):
        if self.device.type != "cuda":
            yield
            return
        from .qwen4_refine_staging import Pipeline
        with Pipeline(self.rt, self.shape.layers) as stage:
            self.pipeline = stage
            try:
                yield
            finally:
                self.pipeline = None

    def release_cache(self):
        if self.pipeline is not None:
            self.pipeline.clear()
            torch.cuda.empty_cache()

    def lookup(self, x):
        # Same immutable FP8 PLE as table_scale/write_shard. Only touch indexed rows.
        z = (x.float()/self.ple_scale).clamp_(-448,448).to(torch.float8_e4m3fn)
        return (z.float()*self.ple_scale).bfloat16()

    @contextmanager
    def layer(self, i, *, slot=None, gains=None, grams=None, backward=False):
        rt = self.rt
        disk_guard.check(self.job.folder)
        layer = rt.blocks[i]
        moe = layer.mlp.experts
        old = vars(moe).get("forward")
        decode = self.experts.decoder(i,slot,gains) if gains is not None else None

        def run(module, *args, **kwargs):
            return _moe(module, *args, **kwargs, grams=grams,
                        gains=gains if backward else None)

        moe.forward = MethodType(run,moe)
        stage = self.pipeline if rt.transform is self.pipeline else None
        try:
            with (stage.layer(i,decode) if stage is not None else nullcontext(decode)) as transform:
                with _weights(rt,transform,self.lookup if decode is not None else None), rt._page(layer):
                    if stage is not None and decode is None:
                        stage.start_next(i+1)
                    yield layer
        finally:
            if old is None:
                del moe.forward
            else:
                moe.forward = old

    def inputs(self, batches):
        return [(ids.to(self.device), mask.long().to(self.device),
                 ((mask.long().cumsum(-1)-1).clamp_min_(0)).to(self.device))
                for ids,mask in batches]

    def start(self, batches):
        embed = self.rt.weight(self.rt.embedding)
        return [embed[ids].repeat(1,1,self.rt.config.hc_count).cpu() for ids,_,_ in batches]

    def forward(self, layer, x, batch):
        ids,mask,pos = batch
        return forward_layer(self.rt.model,layer,x,{"input_ids":ids},mask,pos)

    def advance(self, layer, hidden, batches, *, resident=False):
        for j,batch in enumerate(batches):
            value = self.forward(layer,hidden[j].to(self.device),batch)
            hidden[j] = value if resident else value.cpu()

    @torch.no_grad()
    def gradient(self, ids, slot, gains, total):
        """Accumulate many windows per disk sweep, replay each student block for the VJP."""
        stage = self.pipeline
        if stage is None:
            return self._gradient(ids,slot,gains,total,False)
        stage.plan(long_context=ids.shape[-1]>=8192)
        # Teacher states and backward adjoints only span one layer. The much
        # larger student tape still stays on the host, never in shared VRAM.
        size = ids.numel()*self.shape.hidden*self.rt.config.hc_count*2
        resident = stage.limit >= 2*size
        print(f"Refine · windows {len(ids)} · next BF16 {stage.prefetch} · "
              f"fixed cache ≤ {stage.limit/2**30:.1f} GiB · GPU states {resident}", flush=True)
        with _weights(self.rt,stage,None):
            return self._gradient(ids,slot,gains,total,resident)

    def _gradient(self, ids, slot, gains, total, resident):
        microbatch = 1 if ids.shape[-1]>1024 else 2
        inputs = self.inputs([(x, torch.ones_like(x)) for x in ids.split(microbatch)])
        teacher = self.start(inputs)
        student = teacher.copy()
        tape = []
        for i in range(self.shape.layers):
            with self.layer(i) as layer:
                self.advance(layer,teacher,inputs,resident=resident)
            tape.append(student.copy())
            with self.layer(i,slot=slot,gains=gains[i]) as layer:
                self.advance(layer,student,inputs)
            quant_resume.progress(layer=["FWD",i+1,self.shape.layers])
        gradients = []
        loss = 0.
        rt = self.rt
        with rt._page(None):
            head = rt.weight(rt.head)
            mix = rt.model.hyper_connection_mixer
            for ref, cur in zip(teacher,student,strict=True):
                target = mix(ref.to(self.device)).flatten(0,1)
                with torch.enable_grad():
                    leaf = cur.to(self.device).requires_grad_(True)
                    pred = mix(leaf).flatten(0,1)
                value, dx = _logits_kl(rt,head,target,pred.detach(),total,self.rank_weight)
                loss += value
                adjoint = torch.autograd.grad(pred,leaf,dx)[0]
                gradients.append(adjoint if resident else adjoint.cpu())
            del ref,cur,target,pred,leaf,dx,adjoint
            del head
        del teacher,student
        result = torch.zeros_like(gains)
        for i in reversed(range(self.shape.layers)):
            states = tape.pop()
            page_gain = gains[i].detach().requires_grad_(True)
            with self.layer(i,slot=slot,gains=page_gain,backward=True) as layer:
                for j,batch in enumerate(inputs):
                    with torch.enable_grad():
                        x = states[j].to(self.device).requires_grad_(True)
                        y = self.forward(layer,x,batch)
                        dh,dg = torch.autograd.grad(y,(x,page_gain),gradients[j].to(self.device))
                    result[i].add_(dg)
                    gradients[j] = dh if resident else dh.cpu()
                    del dh, dg, x, y
            quant_resume.progress(layer=["BWD",self.shape.layers-i,self.shape.layers])
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite expert adjoint")
        return loss,result

    @torch.no_grad()
    def hessian_layer(self, i, hidden, batches, *, slot, target, gains):
        # Collect separate input covariances from actually routed teacher rows.
        shape = self.shape
        grams = tuple(torch.zeros((shape.experts, cols//16,16,16),device=self.device)
                      for cols in (shape.hidden,shape.inter))
        with self.layer(i,grams=grams) as layer:
            self.advance(layer,hidden,batches)
            return self.experts.search(i,layer,grams,slot,target,gains[i])
