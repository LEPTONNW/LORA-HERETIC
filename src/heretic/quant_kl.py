# SPDX-License-Identifier: AGPL-3.0-or-later
"""High Quality RCO on a byte-neutral subset of actual GGML matrix choices."""
from __future__ import annotations

import hashlib
import math
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .quant_block import Packed
from .quant_rco import retract, sample, update

STEPS = 32
DRAWS = 2


def exchanges(rows, current, excluded, *, pairs=12):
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


def optimize(dp, objective, saved, commit, deadline, *, steps=STEPS, draws=DRAWS):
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
        logits = retract(prior, costs, dp.budget, allowed)
        moments = torch.zeros_like(costs), torch.zeros_like(costs)
    history = list(restored.get("history", []))
    for i in range(len(history), steps):
        if history and time.monotonic()+max(row["seconds"] for row in history) >= deadline:
            break
        start = time.monotonic()
        leaf = logits.detach().requires_grad_(True)
        values = []
        for j in range(draws):
            print(f"RCO · KL {i+1}/{steps} · sample {j+1}/{draws}", flush=True)
            rng = torch.Generator().manual_seed(714203 + draws*i + j)
            choice, z = sample(leaf, .01**(i/max(1, steps-1)), dp, rng)
            value, grad = objective(choice)
            if not math.isfinite(value) or not torch.isfinite(grad).all():
                raise ValueError("Non-finite calibration KL or gradient")
            z[:,1].backward(grad.detach().to(z)/draws)
            values.append(value)
        logits, moments = update(logits, leaf.grad, moments, costs, dp.budget, allowed, i+1, .15)
        history.append(dict(step=i+1, kl=values, grad_norm=float(leaf.grad.norm()),
                            seconds=round(time.monotonic()-start, 3)))
        commit(dict(logits=logits.tolist(), m=moments[0].tolist(), v=moments[1].tolist(),
                    history=history))
        print(f"RCO · KL backward {i+1}/{steps} · {sum(values)/draws:.6g} nats", flush=True)
    return dp(-logits.log_softmax(1)), history


def _logits(hidden, head, cap):
    out = torch.nn.functional.linear(hidden, head.to(hidden.device))
    return ((out / cap).tanh()*cap if cap else out).float()


@torch.no_grad()
def kl_adjoint(hidden, head, cap, reference, chunk=8192):
    """Full vocabulary KL and dKL/dhidden. Keep one tied-head shard live at a time."""
    logits = torch.cat([_logits(hidden, w, cap) for w in head.split(chunk)], -1)
    logq = logits.log_softmax(-1)
    p = reference.exp()
    loss = (p*(reference-logq)).sum(-1).mean()
    gradient = (logq.exp()-p)/len(hidden)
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

    @torch.no_grad()
    def __post_init__(self):
        import dense31 as d
        from capture_dense31 import Gemma4TextConfig, Gemma4TextRotaryEmbedding, Gemma4RMSNorm

        cfg = Gemma4TextConfig(**d.json.loads((d.cfg/"config.json").read_bytes())["text_config"])
        cfg._attn_implementation = "eager"
        self.cfg, self.device, self.dtype = cfg, torch.device(d.dev), d.bf
        self.keys = {key: i for i, key in enumerate(self.alternatives)}
        self.first = min(int(k.split(".layers.")[1].split(".")[0]) for k in self.keys)
        data = d.load_file(d.work/"calibration_ids.safetensors", device="cpu")
        idx = [0, len(data["train"])//2, len(data["train"])-1]
        ids, pos, seg = [data[k][idx, :128].to(self.device) for k in ("train", "positions", "segments")]
        if ids.shape[1] > cfg.sliding_window or cfg.num_kv_shared_layers:
            raise ValueError("Unsupported KL context")
        length = ids.shape[1]
        self.pos = pos
        causal = torch.ones(length, length, dtype=torch.bool, device=d.dev).triu(1)
        blocked = causal | (seg[:, :, None] != seg[:, None, :])
        self.mask = torch.zeros_like(blocked, dtype=d.bf).masked_fill_(blocked, torch.finfo(d.bf).min)[:,None]
        rope = Gemma4TextRotaryEmbedding(cfg, device=d.dev)
        self.angles = {kind:rope(self.mask, pos, kind) for kind in set(cfg.layer_types)}
        self.used = torch.zeros_like(ids, dtype=torch.bool)
        self.used[:, 15::16] = True
        self.norm = Gemma4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(d.dev,d.bf)
        self.norm.weight.copy_(d.read(d.pre+"norm.weight"))
        self.norm.requires_grad_(False)
        self.cap = cfg.final_logit_softcapping
        ref, self.head = self.reader.pair(d.pre+"embed_tokens.weight",60,measure=False)
        scale = torch.tensor(cfg.hidden_size**.5, dtype=d.bf)
        self.x = (self.head[ids.cpu()]*scale).to(d.dev)
        x = (ref[ids.cpu()]*scale).to(d.dev)
        for i in range(cfg.num_hidden_layers):
            if i % 10 == 0:
                print(f"RCO · KL reference · layer {i+1}/{cfg.num_hidden_layers}", flush=True)
            x = self.layer(i, x, teacher=True)
            if i < self.first:
                self.x = self.layer(i, self.x)
        x = self.norm(x[self.used])
        self.ref = torch.cat([_logits(x, w, self.cap) for w in ref.split(8192)], -1).log_softmax(-1)
        self.info = dict(input_set="GSQ train", windows=idx, tokens_per_window=length,
                         positions=int(self.used.sum()), vocabulary=self.head.shape[0],
                         kl_direction="source || gguf", unit="nats")

    def layer(self, i, x, gates=None, *, teacher=False):
        import dense31 as d
        from capture_dense31 import Gemma4TextDecoderLayer, KVSharingDict
        from .quant_repair import _unpack

        with torch.device("meta"):
            block = Gemma4TextDecoderLayer(self.cfg, i)
        overrides = {}
        state = {}
        for local, key in d.paths(i).items():
            shape = d.hdr[key]["shape"]
            if teacher or len(shape) != 2:
                state[local] = d.read(key)
                continue
            t = self.reader.tensors[self.reader.names[key]]
            if t.n_elements != math.prod(shape):
                raise ValueError(f"Wrong RCO matrix shape: {key}")
            base = _unpack(t.data, t.tensor_type, shape, 1.).to(d.bf)
            state[local] = base
            if key in self.keys:
                j = self.keys[key]
                if gates is None and i >= self.first:
                    raise ValueError("Missing KL selector")
                alt = self.alternatives[key]
                other = _unpack(alt.data, alt.kind, shape, 1.).to(d.bf)
                # Exact endpoints in forward. The softmax Jacobian only needs the difference.
                overrides[local] = torch.lerp(base.float(), other.float(), gates[j]).to(d.bf)
        block.load_state_dict(state, strict=True, assign=True)
        block.eval().requires_grad_(False)
        kwargs = dict(position_embeddings=self.angles[self.cfg.layer_types[i]],
                      attention_mask=self.mask, position_ids=self.pos, shared_kv_states=KVSharingDict(None))
        if overrides:
            return torch.func.functional_call(block, overrides, (x,), kwargs)
        return block(x, **kwargs)

    @torch.no_grad()
    def __call__(self, choice):
        gates = torch.as_tensor(choice, dtype=torch.float32, device=self.device)
        x = self.x
        incoming = {}
        for i in range(self.first, self.cfg.num_hidden_layers):
            incoming[i] = x.cpu()
            x = self.layer(i, x, gates)
        value, seed = kl_adjoint(self.norm(x[self.used]), self.head, self.cap, self.ref)
        with torch.enable_grad():
            hidden = x.detach().requires_grad_(True)
            adjoint, = torch.autograd.grad(self.norm(hidden[self.used]), hidden, seed)
            gates.requires_grad_(True)
            grad = torch.zeros_like(gates)
            for i in reversed(incoming):
                if i % 10 == 0:
                    print(f"RCO · KL backward · layer {i+1}/{self.cfg.num_hidden_layers}", flush=True)
                v = incoming[i].to(self.device).detach().requires_grad_(True)
                out = self.layer(i, v, gates)
                adjoint, local = torch.autograd.grad(out, (v, gates), adjoint, allow_unused=True)
                if local is not None:
                    grad.add_(local)
                del out, v
        return value, grad.cpu()


@torch.no_grad()
def _option(key, fmt):
    import dense31 as d
    import iq31 as iq

    layer = int(key.split(".layers.")[1].split(".")[0])
    _, h, z = iq.imp_x(iq.get_act(layer), iq.slot(key))
    kind = d.gguf.GGMLQuantizationType[fmt]
    width, size = d.gguf.GGML_QUANT_SIZES[kind]
    w = d.read(key, "cpu")
    torch.cuda.manual_seed(int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
    parts = []
    for tile in w.split(512):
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


def refine(handle, search, result, job):
    from .quant_budget import iq2_floors
    from .quant_report import _Weights

    reader = _Weights(handle, torch.device("cpu"))
    current = {r["name"]:result["plan"][reader.names[r["name"]]] for r in search.rows}
    profile = search.plan["profile"]
    exclude = set(iq2_floors()) if profile == "IQ2_S_M" else set()
    protected = {r["name"] for r in result.get("repair", {}).get("remeasured", [])}
    exclude.update(k for k in current if reader.names[k] in protected)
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
    deadline = search.cutoff + search.config["kl_reserve"]
    decision, history = optimize(dp, model, saved, commit, deadline)
    chosen = {key:options[key] for key, use in zip(keys,decision,strict=True) if use}
    summary = dict(model.info, optimizer="RCO Adam", steps=len(history), samples_per_step=DRAWS,
                   alternatives=keys, history=history, changed=list(chosen), selected=False,
                   stop="step_limit" if len(history) == STEPS else "time_budget",
                   final="noise-free log-probability DP")
    if not chosen:
        return None, {}, summary
    delta = sum(v.data.nbytes-reader.tensors[reader.names[k]].n_bytes for k,v in chosen.items())
    if delta:
        raise ValueError("KL optimization changed the GGUF budget")
    layout = dict(search.plan, plan={**current, **{k:keys[k] for k in chosen}})
    return layout, {reader.names[k]:v for k,v in chosen.items()}, summary
