# SPDX-License-Identifier: AGPL-3.0-or-later
"""Full decoder output distillation and per-layer held-out checks."""
from __future__ import annotations

import math
from functools import partial
from weakref import proxy

import torch

from .quant_high import POINTS, OUTPUT_EVERY, TAIL, replay, spans, view, _layer
from .quant_kl import _distribution, kl_adjoint
from .quant_memory import MIB, run_bounded
from .quant_plus_state import check_pause

LONG_CONTEXT = 8192
LONG_POINTS = 32


def points(segments):
    """Avoid separators and the predictable end of each packed chat."""
    from .quant_calibration import CHAT_LENGTH, CHAT_PREFIX
    n = segments.numel()
    i = torch.arange(POINTS)
    if n == CHAT_LENGTH*POINTS and bool(segments.max()):
        within = CHAT_PREFIX + (i*17+7) % (CHAT_LENGTH-CHAT_PREFIX-10)
        return i*CHAT_LENGTH + within
    # Offset each stratum differently. Even the 16K samples now fall within
    # documents, rather than always landing on the inserted EOS tokens.
    return (16*i+2*((3*i+1)%8)+1)*n // (16*POINTS)


def last_rows(x, layout, segments):
    return torch.cat([view(x,s)[0,points(segments[s])] for s in layout])


def long_rows(x, layout):
    """Match the final benchmark's zero-based 8191 threshold, within each sequence."""
    samples = []
    for span in layout:
        seq = view(x, span)[0]
        tail = len(seq) - LONG_CONTEXT + 1
        if tail > 0:
            n = min(tail, LONG_POINTS)
            # Uniform stratum centres. An exactly 8K sequence has one eligible position.
            at = LONG_CONTEXT - 1 + (2*torch.arange(n) + 1) * tail // (2*n)
            samples.append(seq[at])
    if not samples:
        raise ValueError("Missing long-context output validation samples")
    return torch.cat(samples), len(samples)


def metrics(p, logq, sequences):
    if p.shape != logq.shape or not len(p):
        raise ValueError("Mismatched full output validation samples")
    kl = (p.exp()*(p-logq)).sum(-1)
    if not torch.isfinite(kl).all() or kl.min() < -1e-4:
        raise ValueError("Invalid full output validation")
    kl.clamp_min_(0)
    hits = int((p.argmax(-1) == logq.argmax(-1)).sum())
    return dict(kl=float(kl.mean()), kl_p95=float(torch.quantile(kl,.95)),
                top1=100*hits/len(kl), hits=hits, positions=len(kl), sequences=sequences)


def needs_check(depth, layers):
    return depth % OUTPUT_EVERY == 0 or depth in (layers-TAIL, layers)


def _bounded(config, fn):
    import dense31 as d
    width = config.hidden_size
    fixed = 1536*MIB + 16*1024*width*20 + 4*config.vocab_size*POINTS*32
    variable = 16*1024*config.intermediate_size*10 + 2048*MIB
    return run_bounded(fn, (fixed,variable,config.num_key_value_heads),
                       torch.device(d.dev), [])


class OutputKL:
    def __init__(self, public, config, norm, teacher_head, head):
        self.public, self.cfg, self.norm = public, config, norm
        self.teacher_head, self.head = teacher_head, head
        self.cap = config.final_logit_softcapping
        self.anchors = {k:n for n,k in enumerate(public.plan.budget.kl_steps(middle=True))}
        self.early = frozenset(public.plan.budget.kl_steps())

    def due(self, index, step):
        return step-1 in (self.anchors if index >= self.cfg.num_hidden_layers//2 else self.early)

    @classmethod
    def build(cls, public, config):
        import dense31 as d
        from .quant_refine import _PagedEmbedding
        from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

        norm = Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(d.bf)
        norm.requires_grad_(False).eval()
        norm.weight.copy_(d.read(d.pre+"norm.weight", "cpu"))
        key = d.pre+"embed_tokens.weight"
        # The owning cohort retains us. A reference cycle would keep the
        # writable GGUF mapping alive across the next candidate swap.
        obj = cls(proxy(public), config, norm, _PagedEmbedding(public.reader,key,True),
                  _PagedEmbedding(public.reader,key,False))
        print("GSQ · BF16 final output reference · training + held-out", flush=True)
        obj.train_ref, obj.valid_ref, obj.long_ref = _bounded(config,obj.references)
        return obj

    @torch.no_grad()
    def references(self, device, parts):
        public = self.public
        train = public.plan.anchors(middle=True)
        self.context = train[1:]
        count = len(train[0])
        ids, pos, seg = [torch.cat((a,b)) for a,b in zip(train, public.plan.validation, strict=True)]
        layout = spans([1]*count + [s.stop-s.start for s in public.layout])
        x = public.embeddings(ids, self.cfg)[0]
        y = replay(public.reader, self.cfg, 0, self.cfg.num_hidden_layers, x,
                   pos, seg, layout, device, parts, teacher=True)
        # The extra long positions only enter validation. Training anchors never
        # see those rows or their BF16 reference probabilities.
        late, _ = long_rows(y[count:], public.layout)
        hidden = self.norm.to(device)(torch.cat((last_rows(y,layout,seg),late)).to(device))
        refs = _distribution(hidden, self.teacher_head, self.cap).cpu()
        if not torch.isfinite(refs).all():
            raise ValueError("Invalid GSQ teacher distribution")
        return (refs[:count*POINTS].view(count,POINTS,-1),
                refs[count*POINTS:-len(late)], refs[-len(late):])

    @torch.no_grad()
    def _adjoint(self, output, index, step, parts):
        """Reconstruct one frozen suffix layer at a time in reverse order."""
        from .quant_block import forward
        device = output.device
        public = self.public
        if not self.due(index, step):
            raise ValueError("Unexpected output distillation step")
        anchor = self.anchors[step-1]
        pos, seg = (a[anchor:anchor+1] for a in self.context)
        if output.shape[:2] != pos.shape:
            raise ValueError("Unexpected output distillation anchor")
        layout = [slice(0,1)]
        history = []
        cfg = self.cfg
        y = replay(public.reader, cfg, index+1, cfg.num_hidden_layers, output.detach(),
                   pos, seg, layout, device, parts, history=history)
        used = points(seg)
        with torch.enable_grad():
            last = y[0,used].to(device).detach().requires_grad_(True)
            hidden = self.norm.to(device)(last)
            value, adj = kl_adjoint(hidden, self.head, self.cap, self.train_ref[anchor].to(device))
            gradient = torch.zeros_like(y, device=device)
            gradient[0,used.to(device)] = torch.autograd.grad(hidden,last,adj)[0]
        cache = {} if parts == 1 else None
        for i in reversed(range(index+1, cfg.num_hidden_layers)):
            check_pause()
            block, ctx, weights = _layer(public.reader, cfg, i, pos, seg, layout, device, parts,
                                         False, cache=cache)
            with torch.enable_grad():
                x = history.pop().to(device).detach().requires_grad_(True)
                h = forward(block, x, weights, None, *ctx[0], parts)[1]
                gradient = torch.autograd.grad(h, x, gradient)[0]
            del x, h, block, ctx, weights
        if not math.isfinite(value) or not torch.isfinite(gradient).all():
            raise ValueError("Invalid final output KL adjoint")
        return value, gradient

    def loss(self, output, index, step, parts):
        value, grad = self._adjoint(output, index, step, parts)
        # Exact value and first derivative, without keeping the suffix graph.
        return value + ((output-output.detach()).float() * grad.float()).sum()

    @torch.no_grad()
    def advance(self, stream, student, start, end):
        if start == end:
            return student

        def run(device, parts):
            return replay(self.public.reader, self.cfg, start, end, student,
                          stream.positions, stream.segments, self.public.layout, device, parts).cpu()
        return _bounded(self.cfg, run)

    @torch.no_grad()
    def _validate(self, stream, depth, device, parts):
        # stream.student already contains the committed prefix for this depth.
        # Use every remaining layer, the final norm and the actual GGUF tied head.
        layout = self.public.layout
        y = replay(self.public.reader, self.cfg, depth, self.cfg.num_hidden_layers,
                   stream.student, stream.positions, stream.segments, layout, device, parts)
        late, n = long_rows(y, layout)
        hidden = self.norm.to(device)(torch.cat((last_rows(y,layout,stream.segments),late)).to(device))
        logq = _distribution(hidden, self.head, self.cap).cpu()
        return dict(metrics(self.valid_ref, logq[:-len(late)], len(layout)), depth=depth,
                    long_context_8192_plus=metrics(self.long_ref, logq[-len(late):], n))

    def validate(self, stream, depth):
        print(f"GSQ · full output {depth}/{self.cfg.num_hidden_layers} · "
              f"checking {len(self.public.layout)} held-out sequences", flush=True)
        result = _bounded(self.cfg, partial(self._validate,stream,depth))
        late = result["long_context_8192_plus"]
        print(f"GSQ · full output {depth}/{self.cfg.num_hidden_layers} · "
              f"held-out KL {result['kl']:.6f} · P95 {result['kl_p95']:.6f} · "
              f"Top-1 {result['top1']:.2f}% · {result['positions']} positions · "
              f"8K+ KL {late['kl']:.6f} · Top-1 {late['top1']:.2f}% · {late['positions']} positions",
              flush=True)
        return result
