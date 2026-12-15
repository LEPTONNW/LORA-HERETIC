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

STEPS = 32
DRAWS = 2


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


def optimize(dp, objective, saved, commit, deadline, *, steps=STEPS, draws=DRAWS,
             stop_at=None, offset=0):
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
        leaf = logits.detach().requires_grad_(True)
        values = []
        for j in range(draws):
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
        history.append(dict(step=number, kl=values, grad_norm=float(leaf.grad.norm()),
                            seconds=round(time.monotonic()-start, 3)))
        commit(dict(logits=logits.tolist(), m=moments[0].tolist(), v=moments[1].tolist(),
                    history=history))
        print(f"RCO · KL backward {number}/{total} · {sum(values)/draws:.6g} nats", flush=True)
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

        def decode(data, kind, shape):
            # Only BF16 crosses the bus. Avoid a full extra FP32 device copy.
            return _unpack(data, kind, shape, 1., device="cpu").to(d.bf).to(self.device)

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
            if key not in self.keys:
                state[local] = decode(t.data, t.tensor_type, shape)
                continue
            if gates is None:
                raise ValueError("Missing KL selector")
            j, alt = self.keys[key], self.alternatives[key]
            if not torch.is_grad_enabled():
                # The hard forward needs just the chosen endpoint. Decode the
                # other one only for the backward replay of this single layer.
                state[local] = (decode(alt.data, alt.kind, shape) if self._choice[j]
                                else decode(t.data, t.tensor_type, shape))
                continue
            base = state[local] = decode(t.data, t.tensor_type, shape)
            other = decode(alt.data, alt.kind, shape)
            overrides[local] = torch.lerp(base.float(), other.float(), gates[j]).to(d.bf)
        block.load_state_dict(state, strict=True, assign=True)
        block.eval().requires_grad_(False)
        kwargs = dict(position_embeddings=self.angles[self.cfg.layer_types[i]],
                      attention_mask=self.mask, position_ids=self.pos, shared_kv_states=KVSharingDict(None))
        if overrides:
            return torch.func.functional_call(block, overrides, (x,), kwargs)
        return block(x, **kwargs)

    def _forward(self, choice, incoming=None):
        self._choice = choice
        gates = torch.as_tensor(choice, dtype=torch.float32, device=self.device)
        x = self.x
        for i in range(self.first, self.cfg.num_hidden_layers):
            if incoming is not None:
                incoming[i] = x.cpu()
            x = self.layer(i, x, gates)
        return x, gates

    @torch.no_grad()
    def score(self, choice):
        x, _ = self._forward(choice)
        hidden = self.norm(x[self.used])
        logits = torch.cat([_logits(hidden, w, self.cap) for w in self.head.split(8192)], -1)
        return float((self.ref.exp()*(self.ref-logits.log_softmax(-1))).sum(-1).mean())

    @torch.no_grad()
    def __call__(self, choice):
        incoming = {}
        x, gates = self._forward(choice, incoming)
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
def _option(key, fmt, layer_cache=None):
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
        _, h, z = iq.imp_x(layer_cache[layer], iq.slot(key))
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


def _adjacent(reader, rows, current, exclude, profile, job, deadline, *, groups=None):
    from .quant_adjacent import ROTATE, OptionCache, fingerprint, movable, neighborhoods, spec

    # Keep a common set of keys for the two neighborhoods, so the model
    # reference and the prefix activations only have to be computed once.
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
    data = job.state.get("kl_adjacent") if job else None
    if data is None:
        data = dict(signature=signature, optimizers=[None]*len(plans), complete=False)
        if job:
            job.save("KL adjacent", kl_adjacent=data)
    if data["signature"] != signature:
        raise ValueError("KL candidates differ from the saved optimizer coordinates")
    states = data["optimizers"]
    layer_cache = {}
    cache = OptionCache(job, lambda key, fmt: _option(key, fmt, layer_cache))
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
            model = ModelKL(reader, options)
        else:
            if list(options) != list(model.keys):
                raise ValueError("KL gate order changed")
            model.alternatives = options
        active = which
        return model

    def commit(state):
        states[which] = state
        if job:
            job.save(f"KL {state['history'][-1]['step']}/{STEPS}", kl_adjacent=data)

    def history():
        return sorted((dict(row, neighborhood=i+1) for i, st in enumerate(states)
                       if st for row in st["history"]), key=lambda h: h["step"])

    print(f"RCO · actual KL · {len(plans[0])} variable matrices · current + 1 neighbor · "
          f"{len(plans)} neighborhoods · {DRAWS} samples/step", flush=True)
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
                                steps=STEPS//len(plans), stop_at=stop, offset=start-begin)
            if len(local) < stop:
                break
        data["complete"] = True
        if job:
            job.save("KL selection", kl_adjacent=data)

    # Compare noise-free DP winners on training KL only. The winner must
    # still beat the original GGUF on the independent selection set.
    finalists = []
    choices = {}
    for i, state in enumerate(states):
        if state is not None:
            logits = torch.tensor(state["logits"], dtype=dps[i].costs.dtype)
            choices[i] = dps[i](-logits.log_softmax(1))
    if not choices:
        raise ValueError("No saved KL optimizer steps")
    for i in choices:
        score = activate(i).score(choices[i]) if len(choices)>1 else None
        if score is not None and not math.isfinite(score):
            raise ValueError("Invalid KL after noise-free DP")
        finalists.append(dict(neighborhood=i+1, kl=score, changed=int(choices[i].sum())))
    best = min(finalists, key=lambda r: (r["kl"], r["changed"]))["neighborhood"]-1
    model = activate(best)
    selected = {k: model.alternatives[k] for k, use in zip(plans[best], choices[best], strict=True) if use}
    log = history()
    summary = dict(model.info, mode="all_adjacent", variable_matrices=len(plans[best]),
                   protected_matrices=len(current)-len(plans[best]), choices_per_matrix=2,
                   neighborhood_count=len(plans), rotate_every=ROTATE, finalists=finalists,
                   winning_neighborhood=best+1, optimizer="RCO Adam", steps=len(log),
                   samples_per_step=DRAWS, alternatives=plans[best], neighborhoods=plans,
                   history=log, changed=list(selected), selected=False,
                   packed_cache_bytes=sum(v[1] for v in cache.entries.values()),
                   stop="step_limit" if len(log)==STEPS else "time_budget",
                   final="noise-free log-probability DP")
    if groups:
        summary.update(joint_kl=True, variable_group_bytes=dps[best].targets,
                       moving_groups=sorted(active_groups))
    return plans[best], selected, summary


def refine(handle, search, result, job):
    from .quant_budget import iq2_floors
    from .quant_report import _Weights

    reader = _Weights(handle, torch.device("cpu"))
    current = {r["name"]:result["plan"][reader.names[r["name"]]] for r in search.rows}
    profile = search.plan["profile"]
    exclude = set(iq2_floors()) if profile == "IQ2_S_M" else set()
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
                                          groups=search.groups)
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
    return layout, {reader.names[k]:v for k,v in chosen.items()}, summary
