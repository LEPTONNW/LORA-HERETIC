# SPDX-License-Identifier: AGPL-3.0-or-later
"""Actual calibration KL for every eligible decoder matrix at fixed GGUF bytes."""
from __future__ import annotations

import hashlib
import math
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .quant_block import Packed
from .quant_groups import GroupDP
from .quant_rco import retract, sample, update
from .quant_resume import progress

STEPS = 32
DRAWS = 2
WINDOWS_PER_PASS = 2


def exchanges(rows, current, excluded, *, pairs=12):
    """Only for resuming a KL stage already started with the old pair format."""
    """Select opposite equal-sized changes so a feasible alternative always exists."""
    groups = defaultdict(list)
    for row in rows:
        key = row["name"]
        if row["layer"] < 60 and key not in excluded:
            groups[row["n"]].append(row)
    pool = []
    for group in groups.values():
        for i, left in enumerate(group):
            a = current[left["name"]]
            for right in group[i+1:]:
                b = current[right["name"]]
                if a == b:
                    continue
                def gain(r, x, y):
                    return r["influence"]*(r["types"][x]["validation"] - r["types"][y]["validation"])
                pool.append((gain(left,a,b)+gain(right,b,a), left["name"], right["name"]))
    selected = {}
    for _, x, y in sorted(pool, reverse=True):
        if x in selected or y in selected:
            continue
        selected[x], selected[y] = current[y], current[x]
        if len(selected) == 2*pairs:
            break
    return selected


class ByteDP:
    """Exact attainable cost, including the incumbent. Values are minimized."""
    def __init__(self, sizes):
        costs = np.array(sizes, dtype=np.int64)
        self.order = costs.argsort(axis=1)
        self.rows = np.arange(len(costs))
        lo = costs.min(1)
        diff = costs.max(1)-lo
        unit = int(np.gcd.reduce(diff))
        if unit <= 0:
            raise ValueError("No distinct GGUF costs")
        self.delta = diff//unit
        self.cap = int((costs[:, 0]-lo).sum()//unit)
        self.costs = torch.tensor(costs, dtype=torch.float64)/1e7
        self.budget = float(self.costs[:, 0].sum())

    def __call__(self, scores):
        x = scores.detach().numpy()[self.rows[:,None], self.order]
        prev = np.full(self.cap+1, np.inf)
        prev[0] = 0.
        back = np.zeros((len(x), len(prev)), dtype=bool)
        for i, d in enumerate(self.delta):
            cur = prev+x[i,0]
            if d <= self.cap:
                alt = prev[:self.cap+1-d]+x[i,1]
                back[i,d:] = alt < cur[d:]
                np.minimum(alt, cur[d:], out=cur[d:])
            prev = cur
        p = self.cap
        if not np.isfinite(prev[p]):
            raise ValueError("No feasible KL assignment")
        out = np.zeros(len(x), dtype=np.int64)
        for i in self.rows[::-1]:
            option = int(back[i,p])
            p -= option*self.delta[i]
            out[i] = self.order[i, option]
        return out


def _chunked_draws(objective, choices, width, prefetch, indices, span, inputs, number):
    """Reuse each hard assignment across chunks. Average by KL positions, not chunks."""
    from .quant_pipeline import run_draws
    totals = None
    stats = dict(parallel=1, retry=False, prefetch=prefetch)
    windows, tokens, positions = [], 0, 0
    for start in range(0, len(indices), span):
        chunk = indices[start:start+span]
        data = objective.prepare_batch(chunk) if start else inputs
        if data["windows"] != chunk or data["positions"] <= 0:
            raise ValueError("Incomplete RCO KL chunk")
        print(f"RCO · KL {number}/{STEPS} · windows {start+1}-{start+len(chunk)}/{len(indices)}", flush=True)
        results, wave = run_draws(objective, choices, width, prefetch)
        if wave["retry"]:
            stats["retry"] = True
            width, prefetch = 1, False
        stats.update(unique_draws=wave["unique_draws"], prefetch=prefetch,
                     parallel=max(stats["parallel"], wave["parallel"]))
        n = data["positions"]
        if totals is None:
            totals = [(value*n, grad*n) for value, grad in results]
        else:
            totals = [(v+value*n, g.add_(grad, alpha=n))
                      for (v, g), (value, grad) in zip(totals, results, strict=True)]
        windows.extend(chunk)
        positions += n
        tokens += data["tokens"]
    inputs.update(windows=windows, tokens=tokens, positions=positions,
                  chunks=math.ceil(len(indices)/span))
    return [(v/positions, g/positions) for v, g in totals], stats


def optimize(dp, objective, saved, commit, deadline, *, steps=STEPS, draws=DRAWS,
             stop_at=None, offset=0, schedule=None, draw_limit=None):
    """objective returns actual forward KL and its derivative w.r.t. each alternative gate."""
    costs = dp.costs
    allowed = torch.ones_like(costs, dtype=torch.bool)
    restored = saved or {}
    if restored:
        logits, m, v = [torch.tensor(restored[k], dtype=costs.dtype) for k in ("logits","m","v")]
        moments = m, v
    else:
        prior = torch.zeros_like(costs)
        prior[:, 0] = 1.
        logits = (dp.retract(prior) if isinstance(dp, GroupDP)
                  else retract(prior, costs, dp.budget, allowed))
        moments = torch.zeros_like(costs), torch.zeros_like(costs)
    history = list(restored.get("history", []))
    for i in range(len(history), steps if stop_at is None else stop_at):
        number = i + offset + 1
        total = STEPS if stop_at is not None else steps
        if history and time.monotonic()+max(row["seconds"] for row in history) >= deadline:
            break
        start = time.monotonic()
        inputs = {}
        span = schedule.get("cache_windows") if schedule else None
        if schedule:
            # A global step, not a neighborhood-local Adam index. All
            # Gumbel draws use the same reference and the same input.
            indices = schedule["batches"][number-1]
            inputs = objective.prepare_batch(indices[:span])
            if not span:
                print(f"RCO · KL {number}/{total} · {inputs['tokens']:,} input tokens · "
                      f"{inputs['positions']:,} KL positions", flush=True)
        leaf = logits.detach().requires_grad_(True)
        values = []
        extra = {}
        if draw_limit:
            from .quant_pipeline import run_draws
            from .quant_sampling import plan_step, disagreement
            width, prefetch = objective.capacity(draw_limit)
            # One serial pair per neighborhood measures this machine, model and budget.
            if not history:
                width, prefetch = 1, False
            elif any(row["retry"] for row in history):
                width, prefetch = 1, False
            elif any(r["parallel"] > 1 and r["draw_seconds"]/r["draws"] >
                     history[0]["draw_seconds"]/2 for r in history[-3:]):
                width = 1
            draws = plan_step(history, draw_limit, width)
            width = min(width,draws)
            print(f"RCO · KL {number}/{total} · Gumbel {draws}/{draw_limit} · "
                  f"parallel {width} · prefetch {prefetch}",flush=True)
            started = time.monotonic()
            batch = []
            for j in range(draws):
                rng = torch.Generator().manual_seed(714203 + draw_limit*(number-1) + j)
                batch.append(sample(leaf,.01**(i/max(1,steps-1)),dp,rng))
            choices = [c for c,_ in batch]
            if span:
                scores, extra = _chunked_draws(objective, choices, width, prefetch, indices,
                                               span, inputs, number)
            else:
                scores,extra = run_draws(objective,choices,width,prefetch)
            extra.update(draws=draws,disagreement=disagreement(choices),
                         draw_seconds=round(time.monotonic()-started,6))
        elif span:
            batch = [sample(leaf, .01**(i/max(1, steps-1)), dp,
                            torch.Generator().manual_seed(714203 + draws*(number-1) + j))
                     for j in range(draws)]
            scores, _ = _chunked_draws(objective, [c for c, _ in batch], 1, False, indices,
                                       span, inputs, number)
        for j in range(draws):
            if draw_limit or span:
                _, z = batch[j]
                value, grad = scores[j]
            else:
                print(f"RCO · KL {number}/{total} · sample {j+1}/{draws}", flush=True)
                rng = torch.Generator().manual_seed(714203 + draws*(number-1) + j)
                choice, z = sample(leaf, .01**(i/max(1, steps-1)), dp, rng)
                value, grad = objective(choice)
            if not math.isfinite(value) or not torch.isfinite(grad).all():
                raise ValueError("Non-finite calibration KL or gradient")
            z[:,1].backward(grad.detach().to(z)/draws)
            values.append(value)
        if isinstance(dp, GroupDP):
            logits, moments = dp.update(logits, leaf.grad, moments, i+1, .15)
        else:
            logits, moments = update(logits, leaf.grad, moments, costs, dp.budget, allowed, i+1, .15)
        history.append(dict(step=number, kl=values, kl_scope="calibration_gumbel_pre_update",
                            grad_norm=float(leaf.grad.norm()), **inputs, **extra,
                            seconds=round(time.monotonic()-start, 3)))
        commit(dict(logits=logits.tolist(), m=moments[0].tolist(), v=moments[1].tolist(),
                    history=history))
        print(f"RCO · KL backward {number}/{total} · calibration loss (pre-update) "
              f"{math.fsum(values)/draws:.6g} nats · mean of {draws} draws", flush=True)
    return dp(-logits.log_softmax(1)), history


def _logits(hidden, head, cap):
    out = torch.nn.functional.linear(hidden, head.to(hidden.device))
    return ((out / cap).tanh()*cap if cap else out).float()


@torch.no_grad()
def _raw_logits(hidden, head, cap, chunk=8192):
    logits = hidden.new_empty((len(hidden), len(head)), dtype=torch.float32)
    for dst, w in zip(logits.split(chunk, 1), head.split(chunk), strict=True):
        dst.copy_(_logits(hidden, w, cap))
    return logits


@torch.no_grad()
def _distribution(hidden, head, cap, chunk=8192, *, capture=None):
    """One FP32 buffer per distribution. Normalize complete rows with bounded scratch."""
    logits = _raw_logits(hidden, head, cap, chunk)
    if capture is not None:
        capture(logits)
    return normalize_logits(logits)


def normalize_logits(logits):
    for rows in logits.split(64):
        rows.copy_(rows.log_softmax(-1))
    return logits


@torch.no_grad()
def _divergence(reference, logq, *, gradient=False, row_weights=None, observations=None):
    # With 17 windows a single distribution exceeds 1 GiB. Reuse the
    # candidate buffer for dKL/dlogits, normalized over the entire step.
    if reference.shape != logq.shape:
        raise ValueError("Mismatched KL distributions")
    losses = []
    for ref, q in zip(reference.split(64), logq.split(64), strict=True):
        p = ref.exp()
        losses.append((p*(ref-q)).sum(-1))
        if gradient:
            q.exp_().sub_(p).div_(len(logq))
    losses = torch.cat(losses)
    if observations is not None:
        observations.append(losses.detach())
    if row_weights is not None:
        if row_weights.shape != losses.shape:
            raise ValueError("KL row weight count differs from the calibration mask")
        if gradient:
            logq.mul_(row_weights[:, None])
        losses = losses * row_weights
    return losses.mean()


@torch.no_grad()
def kl_adjoint(hidden, head, cap, reference, chunk=8192, *, row_weights=None, observations=None):
    """Full vocabulary KL and dKL/dhidden. Keep one tied-head shard live at a time."""
    gradient = _distribution(hidden, head, cap, chunk)
    loss = _divergence(reference, gradient, gradient=True, row_weights=row_weights, observations=observations)
    adjoint = torch.zeros_like(hidden, dtype=torch.float32)
    with torch.enable_grad():
        x = hidden.detach().requires_grad_(True)
        for w, g in zip(head.split(chunk), gradient.split(chunk, -1), strict=True):
            out = _logits(x, w, cap)
            adjoint.add_(torch.autograd.grad(out, x, g)[0])
    return float(loss), adjoint.to(hidden.dtype)


@dataclass
class ModelKL:
    """Replay the selected layers in reverse, differentiating all intervening blocks."""
    reader: object
    alternatives: dict
    training: tuple | None = None
    stride: int = 16
    chat_positions: list | None = None
    adaptive: bool = False
    safe: bool = False
    teacher_cache: object = None
    defer_teacher: bool = False
    capture: object = None
    projection_observer: object = None

    @torch.no_grad()
    def __post_init__(self):
        import dense31 as d
        from capture_dense31 import Gemma4TextConfig, Gemma4TextRotaryEmbedding, Gemma4RMSNorm

        cfg = Gemma4TextConfig(**d.json.loads((d.cfg/"config.json").read_bytes())["text_config"])
        cfg._attn_implementation = "eager"
        self.cfg, self.device, self.dtype = cfg, torch.device(d.dev), d.bf
        self.keys = {key: i for i, key in enumerate(self.alternatives)}
        self.first = min((int(k.split(".layers.")[1].split(".")[0]) for k in self.keys), default=0)
        self.rope = Gemma4TextRotaryEmbedding(cfg, device=d.dev)
        self.norm = Gemma4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(d.dev,d.bf)
        self.norm.weight.copy_(d.read(d.pre+"norm.weight"))
        self.norm.requires_grad_(False)
        self.cap = cfg.final_logit_softcapping
        if self.defer_teacher and hasattr(self.reader, "paged_head"):
            self.source_head = None
            self.head = self.reader.paged_head(d.pre+"embed_tokens.weight", False)
        else:
            self.source_head, self.head = self.reader.pair(d.pre+"embed_tokens.weight",60,measure=False,
                                                            student_only=self.defer_teacher)
        self.info = dict(vocabulary=self.head.shape[0], kl_direction="source || gguf", unit="nats")
        if self.training is None:
            data = d.load_file(d.work/"calibration_ids.safetensors", device="cpu")
            idx = [0, len(data["train"])//2, len(data["train"])-1]
            inputs = [data[k][idx, :128].to(self.device) for k in ("train", "positions", "segments")]
            self._reference(*inputs)
            del self.source_head
            self.info.update(input_set="GSQ train", windows=idx, tokens_per_window=inputs[0].shape[1],
                             positions=int(self.used.sum()))

    @torch.no_grad()
    def prepare_batch(self, indices, *, capture=None):
        self.ref = None  # Release the previous full-vocabulary distribution before rebuilding it.
        self.capture = self.teacher_cache.writer(indices) if self.teacher_cache else capture
        inputs = [torch.as_tensor(a[indices], dtype=torch.long, device=self.device) for a in self.training]
        if self.adaptive and self.prefetch_ok():
            from .quant_pipeline import recoverable, release
            try:
                self._reference(*inputs, prefetch=True)
            except (MemoryError,RuntimeError) as exc:
                if not recoverable(exc):
                    raise
                self.safe = True
            if self.safe:
                print("RCO · KL · retrying reference without lookahead",flush=True)
                release(self)
                self._reference(*inputs)
        else:
            self._reference(*inputs)
        return dict(windows=indices, tokens=inputs[0].numel(), positions=int(self.used.sum()))

    @torch.no_grad()
    def prepare_inputs(self, ids, pos, seg, scored=None, *, student=True):
        cfg = self.cfg
        if getattr(self, "prompt_mix", False):
            from .quant_refine_attention import inputs
            ids = inputs(self, ids, pos, seg, scored)
            cpu_ids = ids.cpu()
            scale = torch.tensor(cfg.hidden_size**.5, dtype=self.dtype)
            self.x = (self.head[cpu_ids]*scale).to(self.device) if student else None
            return cpu_ids, scale
        if ids.shape[1] > cfg.sliding_window or cfg.num_kv_shared_layers:
            raise ValueError("Unsupported KL context")
        length = ids.shape[1]
        self.pos = pos
        causal = torch.ones(length, length, dtype=torch.bool, device=self.device).triu(1)
        blocked = causal | (seg[:, :, None] != seg[:, None, :])
        self.mask = torch.zeros_like(blocked, dtype=self.dtype).masked_fill_(blocked, torch.finfo(self.dtype).min)[:,None]
        self.angles = {kind:self.rope(self.mask, pos, kind) for kind in set(cfg.layer_types)}
        self.used = torch.zeros_like(ids, dtype=torch.bool)
        self.used[:, self.stride-1::self.stride] = True
        if scored is not None:
            if scored.shape != (len(ids), length//self.stride):
                raise ValueError("Unexpected refinement position count")
            self.used.zero_().scatter_(1, scored, True)
        elif self.chat_positions is not None:
            chat = torch.zeros_like(self.used[0])
            chat[self.chat_positions] = True
            self.used = torch.where(seg[:, -1:] != 0, chat, self.used)
        scale = torch.tensor(cfg.hidden_size**.5, dtype=self.dtype)
        cpu_ids = ids.cpu()
        self.x = (self.head[cpu_ids]*scale).to(self.device) if student else None
        return cpu_ids, scale

    @torch.no_grad()
    def _reference(self, ids, pos, seg, *, prefetch=False):
        hidden = self._teacher_hidden(ids, pos, seg, prefetch=prefetch)
        self.ref = _distribution(hidden, self.source_head, self.cap, capture=self.capture)

    @torch.no_grad()
    def teacher_logits(self, indices, *, prefetch, width, notify):
        """Refine needs only pre-softmax BF16 scores, with no student pass."""
        inputs = [torch.as_tensor(a[indices], dtype=torch.long, device=self.device) for a in self.training]
        hidden = self._teacher_hidden(*inputs, prefetch=prefetch, student=False, width=width, notify=notify)
        return _raw_logits(hidden, self.source_head, self.cap)

    def _teacher_hidden(self, ids, pos, seg, scored=None, *, prefetch, student=True, width=WINDOWS_PER_PASS, notify=None):
        if self.source_head is None:
            import dense31 as d
            key = d.pre+"embed_tokens.weight"
            self.source_head = (self.reader.paged_head(key, True) if hasattr(self.reader, "paged_head")
                                else d.read(key, "cpu"))
        cpu_ids, scale = self.prepare_inputs(ids, pos, seg, scored, student=student)
        cfg = self.cfg
        x = (self.source_head[cpu_ids]*scale).to(self.device)

        def report(i):
            if notify:
                notify(i+1, cfg.num_hidden_layers)
                return
            progress(layer=["BF16", i+1, cfg.num_hidden_layers])
            if i % 10 == 0:
                suffix = " · prefetch" if prefetch else ""
                print(f"RCO · KL reference · layer {i+1}/{cfg.num_hidden_layers}{suffix}", flush=True)

        if prefetch:
            from .quant_pipeline import Transfers
            with Transfers(self.device,1) as pipe:
                def teacher(i,upload):
                    return self.read_layer(i, (), teacher=True, upload=upload)
                for i, payload in pipe.layers(range(cfg.num_hidden_layers),teacher):
                    report(i)
                    with pipe.lane(0):
                        x = self.layer(i,x,teacher=True,prepared=payload,width=width)
                        if student and i < self.first:
                            self.x = self.layer(i,self.x)
                    pipe.join()
                    del payload
        else:
            for i in range(cfg.num_hidden_layers):
                report(i)
                x = self.layer(i, x, teacher=True, width=width)
                if student and i < self.first:
                    self.x = self.layer(i, self.x)
        return self.norm(x[self.used])

    def prefetch_ok(self):
        from .quant_sampling import GIB, device_room, host_room
        return (self.device.type == "cuda" and not self.safe
                and host_room() >= GIB and device_room(self.device) >= 6*GIB)

    def capacity(self,limit):
        from .quant_sampling import capacity, device_room, host_room
        if not self.prefetch_ok():
            return 1,False
        import dense31 as d
        layer = max(sum(math.prod(d.hdr[k]["shape"]) for k in d.paths(i).values())
                    for i in range(self.cfg.num_hidden_layers))*self.x.element_size()
        activation = self.x.numel()*self.x.element_size()*(self.cfg.num_hidden_layers-self.first)
        return capacity(host_room(), device_room(self.device),activation,layer,limit=limit)

    @torch.no_grad()
    def read_layer(self, i, choices, *, teacher=False, backward=False, upload=None):
        """Materialize each endpoint at most once for all live samples."""
        import dense31 as d
        from .quant_repair import _unpack

        def decode(data, kind, shape):
            if self.device.type == "cuda" and not self.safe:
                from .quant_cuda import decode as cuda_decode
                decoded = cuda_decode(data, kind, shape, self.device, upload=upload)
                if decoded is not None:
                    return decoded.to(d.bf)
            if hasattr(self.reader, "paged_head") and not upload and len(shape) == 2:
                # Avoid an entire FP32 matrix plus its BF16 copy in host memory.
                out = torch.empty(shape, dtype=d.bf, device=self.device)
                for start in range(0, shape[0], 256):
                    dst = out[start:start+256]
                    raw = data.reshape(shape[0], -1)[start:start+len(dst)]
                    dst.copy_(_unpack(raw, kind, tuple(dst.shape), 1., device="cpu"))
                return out
            value = _unpack(data, kind, shape, 1., device="cpu").to(d.bf)
            return upload(value) if upload else value.to(self.device)

        state, endpoints = {}, {}
        for local, key in d.paths(i).items():
            shape = d.hdr[key]["shape"]
            if teacher or len(shape) != 2:
                if teacher and len(shape) == 2 and not self.safe:
                    from .quant_bf16 import cached_matrix
                    mapped = getattr(self.reader, "mapped", None)
                    source = self.reader if mapped is not None else d
                    value = cached_matrix(getattr(source, "store", None), key, self.device,
                                          upload=upload, mapped=mapped)
                    if value is not None:
                        state[local] = value
                        continue
                if teacher and hasattr(self.reader, "mapped"):
                    value = self.reader.mapped(key)
                    state[local] = upload(value) if upload else value.to(self.device)
                else:
                    state[local] = upload(d.read(key,"cpu")) if upload and self.device.type=="cuda" else d.read(key)
                continue
            t = self.reader.tensors[self.reader.names[key]]
            if t.n_elements != math.prod(shape):
                raise ValueError(f"Wrong RCO matrix shape: {key}")
            if key not in self.keys:
                state[local] = decode(t.data, t.tensor_type, shape)
                continue
            if not choices and not backward:
                raise ValueError("Missing KL selector")
            j, alt = self.keys[key], self.alternatives[key]
            base = decode(t.data,t.tensor_type,shape) if backward or any(not c[j] for c in choices) else None
            other = decode(alt.data,alt.kind,shape) if backward or any(c[j] for c in choices) else None
            endpoints[local] = (j,base,other)
        return state,endpoints

    def _load_layer(self, i, gates=None, *, teacher=False, prepared=None, choice=None, gains=None):
        from capture_dense31 import Gemma4TextDecoderLayer, KVSharingDict
        from dense31 import bf
        backward = torch.is_grad_enabled() and gates is not None
        if choice is None and gates is not None and not backward:
            choice = self._choice
        if prepared is None:
            prepared = self.read_layer(i, () if choice is None else (choice,),
                                       teacher=teacher, backward=backward)
        shared,endpoints = prepared
        state,overrides = shared.copy(),{}
        if gains is not None:
            if endpoints:
                raise ValueError("Scale refinement requires a fixed GGUF plan")
            for name, gain in gains.items():
                weight = state[name]
                blocks = weight.reshape(*gain.shape, -1)
                overrides[name] = (blocks * gain[..., None]).reshape_as(weight).to(bf)
        with torch.device("meta"):
            block = Gemma4TextDecoderLayer(self.cfg, i)
        for local,(j,base,other) in endpoints.items():
            if backward:
                state[local] = base
                overrides[local] = torch.lerp(base.float(),other.float(),gates[j]).to(bf)
            else:
                state[local] = other if choice[j] else base
        block.load_state_dict(state, strict=True, assign=True)
        block.eval().requires_grad_(False)
        if self.projection_observer is not None:
            self.projection_observer(i, block)
        angles = self.angles[self.cfg.layer_types[i]]

        def apply(x, span):
            kwargs = dict(position_embeddings=tuple(a[span] for a in angles),
                          attention_mask=None if self.mask is None else self.mask[span], position_ids=self.pos[span],
                          shared_kv_states=KVSharingDict(None))
            if overrides:
                return torch.func.functional_call(block, overrides, (x,), kwargs)
            return block(x, **kwargs)

        return apply

    def _spans(self, width=WINDOWS_PER_PASS):
        count = len(self.pos)
        for start in range(0, count, width):
            yield slice(start, min(start+width, count))

    def layer(self, i, x, gates=None, *, teacher=False, prepared=None, choice=None, width=WINDOWS_PER_PASS):
        apply = self._load_layer(i, gates, teacher=teacher, prepared=prepared, choice=choice)
        if self.training is None:
            return apply(x, slice(None))
        return torch.cat([apply(x[span], span) for span in self._spans(width)])

    def _backward_layer(self, i, x, gates, adjoint, grad, *, prepared=None):
        if self.training is None:
            v = x.to(self.device).detach().requires_grad_(True)
            out = self.layer(i, v, gates)
            dx, local = torch.autograd.grad(out, (v, gates), adjoint, allow_unused=True)
            if local is not None:
                grad.add_(local)
            return dx
        # Unpack the two endpoints once per layer. Only their shared lerp
        # graph survives between passes. The seed already averages all
        # positions, including a final pass with a single window.
        apply = self._load_layer(i, gates, prepared=prepared)
        previous = torch.empty_like(adjoint)
        for span in self._spans():
            v = x[span].to(self.device).detach().requires_grad_(True)
            out = apply(v, span)
            dx, local = torch.autograd.grad(out, (v, gates), adjoint[span],
                                            retain_graph=span.stop < len(x), allow_unused=True)
            previous[span] = dx
            if local is not None:
                grad.add_(local)
            del out, v
        return previous

    def _forward(self, choice, incoming=None, resident=0):
        self._choice = choice
        gates = torch.as_tensor(choice, dtype=torch.float32, device=self.device)
        x = self.x
        for i in range(self.first, self.cfg.num_hidden_layers):
            progress(layer=["FWD", i+1-self.first, self.cfg.num_hidden_layers-self.first])
            if incoming is not None:
                incoming[i] = x if i-self.first < resident else x.cpu()
            x = self.layer(i, x, gates)
        return x, gates

    @torch.no_grad()
    def score(self, choice):
        x, _ = self._forward(choice)
        hidden = self.norm(x[self.used])
        return float(_divergence(self.ref, _distribution(hidden, self.head, self.cap)))

    @torch.no_grad()
    def __call__(self, choice):
        from .quant_pipeline import resident_layers, release
        resident = resident_layers(self)
        if resident:
            try:
                return self._differentiate(choice, resident)
            except torch.cuda.OutOfMemoryError:
                pass
            release(self)
            print("RCO · CUDA OOM · retry with host history", flush=True)
        return self._differentiate(choice, 0)

    def _differentiate(self, choice, resident):
        incoming = {}
        x, gates = self._forward(choice, incoming, resident)
        value, seed = kl_adjoint(self.norm(x[self.used]), self.head, self.cap, self.ref)
        with torch.enable_grad():
            hidden = x.detach().requires_grad_(True)
            adjoint, = torch.autograd.grad(self.norm(hidden[self.used]), hidden, seed)
            gates.requires_grad_(True)
            grad = torch.zeros_like(gates)
            for i in reversed(list(incoming)):
                progress(layer=["BWD", self.cfg.num_hidden_layers-i, self.cfg.num_hidden_layers-self.first])
                if i % 10 == 0:
                    print(f"RCO · KL backward · layer {i+1}/{self.cfg.num_hidden_layers}", flush=True)
                adjoint = self._backward_layer(i, incoming.pop(i), gates, adjoint, grad)
        return value, grad.cpu()


@torch.no_grad()
def _option(key, fmt, layer_cache=None, *, policies=None):
    import dense31 as d
    import iq31 as iq

    layer = int(key.split(".layers.")[1].split(".")[0])
    h = z = None
    if fmt not in ("Q4_0", "Q5_0", "Q8_0"):
        if layer_cache is None:
            layer_cache = {}
        if layer not in layer_cache:
            layer_cache.clear()
            layer_cache[layer] = iq.get_act(layer)
        x, h, z = iq.imp_x(layer_cache[layer], iq.slot(key))
    kind = d.gguf.GGMLQuantizationType[fmt]
    width, size = d.gguf.GGML_QUANT_SIZES[kind]
    w = d.read(key, "cpu")
    torch.cuda.manual_seed(int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
    parts = []
    policy = policies[fmt][key] if policies and fmt in policies else None
    from .quant_measure import tile_size
    for tile in w.split(tile_size(w.shape[1]) if policy else 512):
        if policy:
            from .quant_joint import encode
            _, encoded, _, _ = encode(tile.to(d.dev).float(), h, z, int(fmt[2]),
                                      dict(policy, expired=None), validation=x[iq.SAMPLES:])
        else:
            _, encoded, _ = iq.cand(tile.to(d.dev).float(), h, z, kind)
        parts.append(encoded.cpu())
    raw = torch.cat(parts).numpy().reshape(len(w), w.shape[1]//width, size)
    return Packed(raw, kind, tuple(w.shape), width)


def _options(keys, job):
    import dense31 as d
    import os

    if not job:
        return {k:_option(k, fmt) for k, fmt in keys.items()}
    cache = dict(job.state.get("options", {}))
    path = job.path("options.bin")
    choices = {}
    with path.open("r+b" if cache else "w+b") as f:
        for key, fmt in keys.items():
            kind = d.gguf.GGMLQuantizationType[fmt]
            width, size = d.gguf.GGML_QUANT_SIZES[kind]
            shape = tuple(d.hdr[key]["shape"])
            n = math.prod(shape)//width*size
            if key in cache:
                raw = f.read(n)
                if len(raw) != n or cache[key] != [fmt, hashlib.sha256(raw).hexdigest()]:
                    raise ValueError("Damaged KL option checkpoint")
                data = np.frombuffer(raw, dtype=np.uint8).reshape(shape[0],shape[1]//width,size)
                choices[key] = Packed(data, kind, shape, width)
            else:
                choices[key] = _option(key, fmt)
                raw = memoryview(choices[key].data).cast("B")
                if len(raw) != n:
                    raise ValueError("Incorrect KL option size")
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
                cache[key] = [fmt, hashlib.sha256(raw).hexdigest()]
                job.save(f"KL options {len(cache)}/{len(keys)}", options=cache)
    return choices


def _adjacent(reader, rows, current, exclude, profile, job, deadline, *, groups=None, policies=None):
    from .quant_adjacent import ROTATE, OptionCache, fingerprint, movable, neighborhoods, spec
    from .quant_sampling import checkpoint_limit

    # Keep a common set of keys so both neighborhoods can share the
    # same model and the same reference for the final DP comparison.
    candidates, active_groups = [], set()
    for plan in neighborhoods(rows, current, exclude, profile, labels=groups):
        sizes = {k: (int(reader.tensors[reader.names[k]].n_bytes), spec(k, fmt)[-1])
                 for k, fmt in plan.items()}
        blocks = defaultdict(list)
        for key, pair in sizes.items():
            blocks[groups[key] if groups else "all"].append(pair)
        moving = {name for name, pairs in blocks.items() if movable(pairs)}
        if moving:
            active_groups.update(moving)
            candidates.append((plan, sizes))
    plans, dps = [], []
    for plan, sizes in candidates:
        if groups:
            plan = {k: v for k, v in plan.items() if groups[k] in active_groups}
        if plan in plans:
            continue
        plans.append(plan)
        pairs = [sizes[k] for k in plan]
        dps.append(GroupDP([groups[k] for k in plan], pairs) if groups else ByteDP(pairs))
    if not plans:
        return None, {}, dict(skipped="no nontrivial adjacent assignment with the same bytes",
                              selected=False, mode="all_adjacent")
    signature = fingerprint(plans, current, labels=groups)
    schedule = None
    if job and job.state.get("kl_recipe"):
        from .quant_calibration import kl_schedule
        info = job.state["kl_calibration"]
        schedule = kl_schedule(info, STEPS)
        # The old soft cutoff could publish a result after a partial pass.
        # Expanded jobs must complete every batch, including after resume.
        deadline = math.inf
        print(f"RCO · KL · {info['recipe']} · {info['tokens']:,} tokens in {STEPS} steps · "
              f"{WINDOWS_PER_PASS} windows/pass · {info['sha256'][:12]}", flush=True)
    draw_limit = checkpoint_limit(job.state) if schedule else None
    dynamic = draw_limit is not None
    data = job.state.get("kl_adjacent") if job else None
    if data is None:
        data = dict(signature=signature, optimizers=[None]*len(plans), complete=False)
        if schedule:
            data["schedule"] = schedule
        if dynamic:
            data["draw_limit"] = draw_limit
        if job:
            job.save("KL adjacent", kl_adjacent=data)
    if data["signature"] != signature:
        raise ValueError("KL candidates differ from the saved optimizer coordinates")
    if data.get("schedule") != schedule:
        raise ValueError("KL calibration schedule differs from the checkpoint.")
    if data.get("draw_limit") != draw_limit:
        raise ValueError("KL sampling policy differs from the checkpoint.")
    states = data["optimizers"]
    layer_cache = {}
    cache = OptionCache(job, lambda key, fmt: _option(key, fmt, layer_cache, policies=policies)
                        if policies else _option(key, fmt, layer_cache))
    model, active = None, None

    def activate(which):
        nonlocal model, active
        if active == which:
            return model
        if model is not None:
            # Drop every view of options.bin before extending it on Windows.
            model.alternatives = {}
        try:
            options = cache.load(plans[which])
        finally:
            layer_cache.clear()
        if model is None:
            model = (ModelKL(reader, options, job.kl_data, schedule["position_stride"],
                             schedule.get("chat_positions"))
                     if schedule else ModelKL(reader, options))
            if (schedule and job.state.get("scale_kl_recipe") and not job.state.get("post_recipe")
                    and (not schedule.get("rolling") or job.state.get("full_joint_teacher"))):
                from .quant_teacher import TeacherCache
                model.teacher_cache = TeacherCache(job, schedule, model.cfg.vocab_size)
            if dynamic:
                model.adaptive = True
                model.safe = any(r.get("retry") for r in history())
        else:
            if list(options) != list(model.keys):
                raise ValueError("KL gate order changed")
            model.alternatives = options
        active = which
        return model

    def commit(state):
        states[which] = state
        if job:
            number = state["history"][-1]["step"]
            job.save(f"KL {number}/{STEPS}", kl_adjacent=data)
            if schedule:
                tokens = sum(row["tokens"] for row in history())
                print(f"RCO · KL saved {number}/{STEPS} · {tokens:,}/{info['tokens']:,} tokens", flush=True)

    def history():
        return sorted((dict(row, neighborhood=i+1) for i, st in enumerate(states)
                       if st for row in st["history"]), key=lambda h: h["step"])

    count = f"2–{draw_limit}" if dynamic else str(DRAWS)
    print(f"RCO · actual KL · {len(plans[0])} variable matrices · current + 1 neighbor · "
          f"{len(plans)} neighborhoods · {count} samples/step", flush=True)
    if not data["complete"]:
        # Each neighborhood has its own Adam trajectory. A changed direction
        # must never inherit gradients or moments for the opposite format.
        for start in range(0, STEPS, ROTATE):
            which = start//ROTATE % len(plans)
            begin = start//(ROTATE*len(plans))*ROTATE
            stop = begin + min(ROTATE, STEPS-start)
            prev = states[which]
            if prev and len(prev["history"]) >= stop:
                continue
            seen = history()
            if seen and time.monotonic()+max(row["seconds"] for row in seen) >= deadline:
                break
            print(f"RCO · KL neighborhood {which+1}/{len(plans)} · steps "
                  f"{start+1}–{start+stop-begin}/{STEPS}", flush=True)
            objective = activate(which)
            _, local = optimize(dps[which], objective, prev, commit, deadline,
                                steps=STEPS//len(plans), stop_at=stop, offset=start-begin,
                                schedule=schedule, draw_limit=draw_limit)
            if len(local) < stop:
                break
        data["complete"] = True
        if job:
            job.save("KL selection", kl_adjacent=data)

    # Keep the single-score fallback for older jobs without a fixed benchmark.
    from . import quant_kl_trials as trials
    paired = trials.enabled(job)
    finalists = []
    choices = {}
    for i, state in enumerate(states):
        if state is not None:
            logits = torch.tensor(state["logits"], dtype=dps[i].costs.dtype)
            choices[i] = dps[i](-logits.log_softmax(1))
    if not choices:
        raise ValueError("No saved KL optimizer steps")
    comparison = None
    log = history()
    if schedule:
        if ([row["step"] for row in log] != list(range(1, STEPS+1))
                or [row["windows"] for row in log] != schedule["batches"]
                or sum(row["tokens"] for row in log) != info["tokens"]
                or sum(row["positions"] for row in log) != info["tokens"] // schedule["position_stride"]):
            raise ValueError("Incomplete KL training coverage.")
        if not paired and len(choices) > 1:
            # On a resumed selection there is no last batch in memory.
            # Always rebuild the same reference. v4 includes each topic in both formats.
            comparison = activate(next(iter(choices))).prepare_batch(schedule["comparison"])
    if paired:
        # A resumed comparison needs only the Adam state and the packed bytes.
        # Drop the training model and all option views before opening the probes.
        model = objective = None
        layer_cache.clear()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        try:
            chosen_plan, selected, comparison, finalists = trials.select(
                reader, job, plans, dps, states, current, groups, cache)
        finally:
            layer_cache.clear()
        best = next((i for i, plan in enumerate(plans)
                     if selected and all(plan.get(k) == fmt for k, fmt in chosen_plan.items())), None)
        from .quant_gemma import HEAD
        model_info = dict(vocabulary=int(reader.store.entries[HEAD].shape[0]),
                          kl_direction="source || gguf", unit="nats")
    else:
        for i in choices:
            score = activate(i).score(choices[i]) if len(choices)>1 else None
            if score is not None and not math.isfinite(score):
                raise ValueError("Invalid KL after noise-free DP")
            finalists.append(dict(neighborhood=i+1, kl=score, changed=int(choices[i].sum())))
        best = min(finalists, key=lambda r: (r["kl"], r["changed"]))["neighborhood"]-1
        model = activate(best)
        model_info = model.info
        chosen_plan = plans[best]
        selected = {k: model.alternatives[k] for k, use in zip(chosen_plan, choices[best], strict=True) if use}
    summary = dict(model_info, mode="all_adjacent", variable_matrices=len(plans[0]),
                   protected_matrices=len(current)-len(plans[0]), choices_per_matrix=2,
                   neighborhood_count=len(plans), rotate_every=ROTATE, finalists=finalists,
                   winning_neighborhood=best+1 if best is not None else None, optimizer="RCO Adam", steps=len(log),
                   samples_per_step=DRAWS, alternatives=chosen_plan, neighborhoods=plans,
                   history=log, changed=list(selected), selected=False,
                   packed_cache_bytes=sum(v[1] for v in cache.entries.values()),
                   stop="step_limit" if len(log)==STEPS else "time_budget",
                   final=trials.VERSION if paired else "noise-free log-probability DP",
                   comparison=comparison)
    if paired:
        summary["probe_winner"] = comparison["winner"]
    if schedule:
        if dynamic:
            summary.update(draw_limit=draw_limit,samples_per_step=[row["draws"] for row in log],
                           model_passes=sum(row["unique_draws"] for row in log),
                           parallel_peak=max(row["parallel"] for row in log),
                           retry_steps=[row["step"] for row in log if row["retry"]])
        summary.update(input_set=info["recipe"], calibration=info, window_schedule="stratified single pass",
                       schedule_version=schedule["version"], tokens_per_window=info["tokens_per_window"],
                       windows=[i for row in log for i in row["windows"]],
                       unique_train_tokens=info["tokens"],
                       sampled_train_tokens=sum(row["tokens"]*len(row["kl"]) for row in log),
                       positions=sum(row["positions"] for row in log), position_stride=schedule["position_stride"],
                       windows_per_pass=WINDOWS_PER_PASS, comparison=comparison)
    if groups:
        summary.update(joint_kl=True, variable_group_bytes=dps[0].targets,
                       moving_groups=sorted(active_groups))
    return chosen_plan, selected, summary


def refine(handle, search, result, job):
    from .quant_budget import iq2_floors, legacy_m
    from .quant_report import _Weights

    reader = _Weights(handle, torch.device("cpu"))
    current = {r["name"]:result["plan"][reader.names[r["name"]]] for r in search.rows}
    profile = search.plan["profile"]
    exclude = set(iq2_floors()) if legacy_m(profile) else set()
    # Neighborhood moves span exactly one precision level.
    exclude.update(key for key, floor in (search.floors or {}).items() if current[key] == floor)
    protected = {r["name"] for r in result.get("repair", {}).get("remeasured", [])}
    exclude.update(k for k in current if reader.names[k] in protected)
    deadline = search.cutoff + search.config["kl_reserve"]
    if job and (job.state.get("options") or job.state.get("kl_step")):
        keys = exchanges(search.rows, current, exclude)
        if not keys:
            return None, {}, dict(skipped="no feasible equal-size precision exchange", selected=False)
        print(f"RCO · actual KL · {len(keys)} variable matrices · {DRAWS} samples/step", flush=True)
        options = _options(keys, job)
        dp = ByteDP([(reader.tensors[reader.names[k]].n_bytes, v.data.nbytes) for k,v in options.items()])
        saved = job.state.get("kl_step") if job else None
        def commit(state):
            if job:
                job.save(f"KL {len(state['history'])}/{STEPS}", kl_step=state)
        model = ModelKL(reader, options)
        decision, history = optimize(dp, model, saved, commit, deadline)
        chosen = {key:options[key] for key, use in zip(keys,decision,strict=True) if use}
        summary = dict(model.info, optimizer="RCO Adam", steps=len(history), samples_per_step=DRAWS,
                       alternatives=keys, history=history, changed=list(chosen), selected=False,
                       stop="step_limit" if len(history) == STEPS else "time_budget",
                       final="noise-free log-probability DP")
        summary["mode"] = "legacy_pairs"
    else:
        keys, chosen, summary = _adjacent(reader, search.rows, current, exclude, profile, job, deadline,
                                          groups=search.groups, policies=search.policies)
    if not chosen:
        return None, {}, summary
    delta = sum(v.data.nbytes-reader.tensors[reader.names[k]].n_bytes for k,v in chosen.items())
    if delta:
        raise ValueError("KL optimization changed the GGUF budget")
    if search.groups:
        changes = defaultdict(int)
        for k, v in chosen.items():
            changes[search.groups[k]] += int(v.data.nbytes) - int(reader.tensors[reader.names[k]].n_bytes)
        if any(changes.values()):
            raise ValueError("Joint KL changed an RCO group budget")
    layout = dict(search.plan, plan={**current, **{k:keys[k] for k in chosen}})
    if "embedding_type" in layout:
        from .quant_gemma import HEAD
        layout.update(embedding_type=current[HEAD], projection_floors=search.floors)
    return layout, {reader.names[k]:v for k,v in chosen.items()}, summary
