# SPDX-License-Identifier: AGPL-3.0-or-later
"""Activation sampling with local Transformers classes and paged decoder weights.

No downloaded Python is executed.  Each forward uses the model's own routing,
masking, rotary embeddings and output normalization. The capture only associates
a tensor with inputs that actually reached that tensor's linear operator.
"""
from __future__ import annotations

from contextlib import contextmanager
from collections import Counter
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import weakref

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import disk_guard, quant_resume
from .layer_stream import CHUNK, DTYPES
from .project_paths import ROOT
from .quant_resume import _json, _path

RECIPE = "portable-hf-inputs-v1"
TRAIN, DEV, LENGTH, SAMPLES = 4000, 64, 1024, 64


class GraphUnavailable(ValueError):
    """The installed local graph cannot be matched to this checkpoint."""


def _model(folder, store):
    if getattr(store, "qwen4", False):
        from .qwen4_calibration import text_model
        from .qwen4_pack import BASE
        from .qwen4_stream import prepare_text
        model = text_model(folder)
        return model, prepare_text(model, store.entries, BASE)
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(folder, local_files_only=True,
                                        trust_remote_code=False).get_text_config()
    # Safetensors often places a small FP32 router ahead of the BF16 blocks.
    sizes = Counter()
    for entry in store.entries.values():
        if entry.dtype in ("BF16", "F16", "F32") and len(entry.shape) >= 2:
            sizes[entry.dtype] += entry.length
    dtype = DTYPES[max(sizes, key=sizes.get)] if sizes else torch.float32
    # Rotary frequencies and other non-persistent buffers need real values.
    with init_empty_weights(include_buffers=False):
        model = AutoModel.from_config(config, dtype=dtype, trust_remote_code=False)
    return model.eval().requires_grad_(False), []


def _keys(entries, names):
    """Map the text-only module to an unambiguous prefix of a full checkpoint."""
    names = list(names)
    if not names:
        raise GraphUnavailable("The text graph has no parameters")
    # Avoid matching e.g. text layers to vision layers with identical shapes.
    anchor = min(names, key=lambda key: (not key.endswith("embed_tokens.weight"), len(key)))
    prefixes = {k[:-len(anchor)] for k in entries if k == anchor or k.endswith("." + anchor)}
    good = [prefix for prefix in prefixes if all(prefix + name in entries for name in names)]
    if not good:
        raise GraphUnavailable(f"Could not bind text parameters beginning with {anchor}")
    if len(good) > 1:
        good = [p for p in good if p in ("", "model.", "model.language_model.", "language_model.")]
    if len(good) != 1:
        raise GraphUnavailable(f"Ambiguous text parameter prefix for {anchor}")
    return good[0]


def _blocks(model):
    # Only outer groups are wrapped. This keeps nested MoE experts, shared
    # attention inputs and intermediate state live for their entire block.
    stack = max((m for m in model.modules() if isinstance(m, nn.ModuleList) and len(m)),
                key=lambda m: sum(p.numel() for p in m.parameters()), default=None)
    if stack is None:
        return []
    return list(dict.fromkeys(stack))


def _expert_stacks(entries):
    """Recover the exact fused parameter views used by local eager MoE layers."""
    groups = {}
    for name in entries:
        match = re.fullmatch(r"(.+\.experts\.)(\d+)\.(gate_proj|up_proj|down_proj)\.weight", name)
        if match:
            prefix, i, role = match.groups()
            groups.setdefault(prefix, {}).setdefault(int(i), {})[role] = name
    stacks = {}
    for prefix, experts in groups.items():
        if sorted(experts) != list(range(len(experts))):
            continue
        for proj, parts in (("gate_up_proj", ("gate_proj","up_proj")), ("down_proj", ("down_proj",))):
            key = prefix + proj
            if key in entries or not all(set(parts) <= row.keys() for row in experts.values()):
                continue
            names = tuple(tuple(experts[i][p] for p in parts) for i in range(len(experts)))
            shapes = {tuple(entries[k].shape) for row in names for k in row}
            if len(shapes) == 1 and len(next(iter(shapes))) == 2:
                rows, width = next(iter(shapes))
                stacks[key] = ((len(names),rows*len(parts),width), names)
    return stacks


class StreamingModel:
    """One layer resident at a time. Keep transform stable through backward."""

    def __init__(self, folder, store, device, transform=None):
        self.device = torch.device(device)
        self.store = store
        self.transform = transform
        self.lookup_transform = None
        self.buffer = bytearray(CHUNK) if self.device.type != "cpu" else None
        self.model, lookups = _model(folder, store)
        self._lookups = lookups
        self.is_qwen4 = bool(getattr(store, "qwen4", False))
        runtime = weakref.proxy(self)
        for lookup in lookups:
            lookup.register_forward_hook(lambda module, args, result: runtime._lookup(module, args, result))
        self.config = self.model.config
        self.blocks = _blocks(self.model)
        self.pages = {block: [] for block in self.blocks}
        self.pages[None] = []
        owner = {module: block for block in self.blocks for module in block.modules()}
        params = dict(self.model.named_parameters(remove_duplicate=False))
        self.stacks = _expert_stacks(store.entries)
        self.prefix = _keys(store.entries.keys() | self.stacks.keys(), params)
        self.embedding = None
        try:
            embed = self.model.get_input_embeddings()
        except (AttributeError, NotImplementedError):
            embed = None
        for path, module in self.model.named_modules():
            for table, persistent in ((module._parameters, True), (module._buffers, False)):
                for leaf, value in table.items():
                    if value is None:
                        continue
                    name = f"{path}.{leaf}" if path else leaf
                    key = self.prefix + name
                    if not persistent and (leaf in module._non_persistent_buffers_set
                                           or key not in store.entries):
                        if value.is_meta:
                            raise GraphUnavailable(f"No local initializer for {key}")
                        table[leaf] = value.to(self.device)
                        continue
                    entry = store.entries.get(key)
                    if key in self.stacks:
                        if self.stacks[key][0] != tuple(value.shape):
                            raise GraphUnavailable(f"Unmatched expert stack at {key}")
                    elif entry is None or tuple(entry.shape) != tuple(value.shape) or entry.dtype not in DTYPES:
                        raise GraphUnavailable(f"Unmatched shape or dtype at {key}")
                    if module is embed and leaf == "weight":
                        self.embedding = key
                    self.pages[owner.get(module)].append((table, leaf, key, value.dtype))
        head = [k for k in ("lm_head.weight", "language_model.lm_head.weight",
                            "model.lm_head.weight", "output.weight") if k in store.entries]
        self.head = head[0] if head else (
            self.embedding if getattr(self.config, "tie_word_embeddings", False) else None)
        bias = self.head.removesuffix(".weight") + ".bias" if self.head else None
        self.bias = bias if bias in store.entries else None

    def close(self):
        # Drop mmap handles without relying on cyclic GC. Windows cannot
        # release or move a checkpoint while an n-gram shard is still mapped.
        for lookup in self._lookups:
            lookup.maps.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _lookup(self, module, args, result):
        if self.lookup_transform is not None:
            return self.lookup_transform(result.to(self.device)).to(result.device)

    def weight(self, key, dtype=None):
        if key in self.stacks:
            shape, parts = self.stacks[key]
            dtype = dtype or DTYPES[self.store.entries[parts[0][0]].dtype]
            stack = torch.empty(shape, device=self.device, dtype=dtype)
            width = shape[1] // len(parts[0])
            for number, names in enumerate(parts):
                for i, source in enumerate(names):
                    stack[number, i*width:(i+1)*width].copy_(self.weight(source, dtype))
            return stack
        item = self.store.entries[key]
        dtype = dtype or DTYPES[item.dtype]
        read_packed = getattr(self.transform, "load_complete", None)
        if read_packed is not None:
            updated = read_packed(key,item.shape,self.device,dtype)
            if updated is not None:
                if tuple(updated.shape)!=tuple(item.shape):
                    raise ValueError(f"Wrong restored shape for {key}")
                return updated.to(device=self.device,dtype=dtype)
        w = item.load(self.device, dtype, self.buffer)
        if self.transform is None:
            return w
        updated = self.transform(key, w)
        if updated is None:
            return w
        if updated.shape != w.shape:
            raise ValueError(f"Wrong transformed shape for {key}")
        return updated.to(device=self.device, dtype=dtype)

    @contextmanager
    def _page(self, block, observe=None):
        originals = []
        tracked = {}
        try:
            for table, leaf, key, dtype in self.pages[block]:
                value = self.weight(key, dtype)
                originals.append((table, leaf, table[leaf]))
                # Keep differentiable transforms intact. Wrapping them in
                # nn.Parameter or loading a state_dict would detach gradients.
                table[leaf] = value
                if observe is not None and 2 <= value.ndim <= 3:
                    tracked[value.untyped_storage().data_ptr()] = (key, value.shape[-1])
            if observe is None:
                yield
            else:
                with _Observe(tracked, observe):
                    yield
        finally:
            for table, leaf, original in reversed(originals):
                table[leaf] = original

    def _paged_forward(self, block, observe, checkpoint):
        implementation = block.forward
        cpu_conv = self.device.type == "cpu" and any(
            isinstance(m, nn.Conv1d) for m in block.modules())

        def forward(*args, **kwargs):
            with self._page(block, observe):
                if cpu_conv and torch.is_grad_enabled():
                    with _CpuConv():
                        return implementation(*args, **kwargs)
                return implementation(*args, **kwargs)

        if checkpoint and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint as recompute

            def paged(*args, **kwargs):
                return recompute(forward, *args, use_reentrant=False, **kwargs)
            return paged
        return forward

    def forward(self, ids, observe=None, *, checkpoint=False, attention_mask=None):
        if ids.ndim != 2:
            raise ValueError("Expected [batch, sequence] token IDs")
        ids = ids.to(device=self.device, dtype=torch.long)
        accepted = inspect.signature(self.model.forward).parameters
        kw = {}
        if "use_cache" in accepted:
            kw["use_cache"] = False
        if attention_mask is not None:
            if "attention_mask" not in accepted or attention_mask.shape != ids.shape:
                raise ValueError("The supplied mask is incompatible with this text graph")
            kw["attention_mask"] = attention_mask.to(self.device)
        elif "attention_mask" in accepted:
            kw["attention_mask"] = torch.ones_like(ids)
        with self._page(None, observe):
            originals = []
            try:
                for block in self.blocks:
                    originals.append((block, vars(block).get("forward")))
                    block.forward = self._paged_forward(block, observe, checkpoint)
                result = self.model(input_ids=ids, **kw)
            finally:
                for block, old in originals:
                    if old is None:
                        del block.forward
                    else:
                        block.forward = old
        hidden = result.last_hidden_state if hasattr(result, "last_hidden_state") else result[0]
        if hidden.ndim != 3 or tuple(hidden.shape[:2]) != tuple(ids.shape):
            raise GraphUnavailable("The model did not return token-aligned text states")
        return hidden

    def project(self, hidden, start=0, stop=None, *, weight=None):
        if self.head is None:
            raise GraphUnavailable("No identifiable language-model head")
        weight = self.weight(self.head) if weight is None else weight
        bias = self.weight(self.bias)[start:stop] if self.bias else None
        logits = F.linear(hidden.to(weight.dtype), weight[start:stop], bias)
        cap = getattr(self.config, "final_logit_softcapping", None)
        if cap:
            logits = torch.tanh(logits / cap) * cap
        scale = getattr(self.config, "logit_scale", None)
        return logits if scale is None else logits * scale


class _ConvAdjoint(torch.autograd.Function):
    """Keep the native low-precision forward and compute the CPU adjoint in FP32."""

    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation, groups):
        ctx.save_for_backward(x, weight, bias)
        ctx.args = stride, padding, dilation, groups
        return F.conv1d(x, weight, bias, *ctx.args)

    @staticmethod
    def backward(ctx, grad):
        x, weight, bias = ctx.saved_tensors
        with torch.enable_grad():
            inputs = [t.detach().float().requires_grad_() for t in (x,weight,bias) if t is not None]
            out = F.conv1d(inputs[0], inputs[1], inputs[2] if bias is not None else None, *ctx.args)
            derivatives = torch.autograd.grad(out, inputs, grad.float())
        return (derivatives[0].to(x), derivatives[1].to(weight),
                derivatives[2].to(bias) if bias is not None else None, None, None, None, None)


class _CpuConv(torch.overrides.TorchFunctionMode):
    # AVX2 oneDNN accepts BF16 depthwise convolutions, then fails in backward.
    # The local context affects neither the CUDA path nor other CPU graphs.
    @staticmethod
    def apply(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if input.dtype in (torch.bfloat16, torch.float16) and torch.is_grad_enabled():
            return _ConvAdjoint.apply(input, weight, bias, stride, padding, dilation, groups)
        return F.conv1d(input, weight, bias, stride, padding, dilation, groups)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.conv1d:
            return self.apply(*args, **(kwargs or {}))
        return func(*args, **(kwargs or {}))


class _Observe(torch.overrides.TorchFunctionMode):
    """Include F.linear on individual views of packed MoE experts."""

    def __init__(self, tracked, record):
        self.tracked = tracked
        self.record = record

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.linear:
            x = args[0] if args else kwargs["input"]
            weight = args[1] if len(args) > 1 else kwargs["weight"]
            found = self.tracked.get(weight.untyped_storage().data_ptr())
            if found and x.shape[-1] == found[1] and x.numel():
                self.record(found[0], x.detach().reshape(-1, found[1]))
        return func(*args, **kwargs)


class _Stats:
    """Independent uniform row reservoirs. Only training data updates moments."""

    def __init__(self, key, x):
        self.total = torch.zeros(x.shape[-1], device=x.device, dtype=torch.float32)
        self.samples = [x.new_empty((SAMPLES, x.shape[-1]), dtype=torch.float32) for _ in range(2)]
        self.count = [0, 0]
        self.rng = [np.random.default_rng(int.from_bytes(hashlib.sha256(
            f"{key}/{i}".encode()).digest()[:8], "little")) for i in range(2)]

    def add(self, x, dev):
        n, prev = len(x), self.count[dev]
        if not dev:
            self.total.add_(x.float().square().sum(0))
        self.count[dev] += n
        rng = self.rng[dev]
        if n + prev <= SAMPLES:
            self.samples[dev][prev:prev+n].copy_(x)
            return
        # Draw the number of new arrivals in the merged uniform reservoir,
        # then replace randomly chosen existing rows, filling unused slots first.
        take = int(rng.hypergeometric(n, prev, SAMPLES))
        if take:
            used = min(prev, SAMPLES)
            slots = np.concatenate((np.arange(used, SAMPLES), rng.choice(
                used, take - (SAMPLES-used), replace=False)))
            source = torch.as_tensor(rng.choice(n, take, replace=False), device=x.device)
            self.samples[dev].index_copy_(0, torch.as_tensor(slots, device=x.device),
                                          x.index_select(0, source).float())

    def move(self, device):
        self.total = self.total.to(device)
        self.samples = [x.to(device) for x in self.samples]

    def result(self):
        if not all(self.count):
            return None
        h = self.total / self.count[0]
        scale = h.mean()
        if not torch.isfinite(scale) or float(scale) <= 0:
            return None
        z, valid = [x[:count] / scale.sqrt() for x, count in zip(self.samples, self.count)]
        if not torch.isfinite(z).all() or not torch.isfinite(valid).all():
            raise ValueError("Non-finite calibration activations")
        return dict(h=(h/scale).clamp_min_(1e-8).cpu().numpy(),
                    z=z.cpu().numpy(), validation=valid.cpu().numpy())


class _Collector:
    def __init__(self):
        self.stats, self.keys = {}, {}
        self.dev = False

    def __call__(self, name, x):
        # An unfused MoE routes the same hidden channels into N separate modules.
        # Pool the observed inputs for that projection instead of retaining an
        # entire layer's reservoir per expert. Never pool different widths.
        group = re.sub(r"(\.experts\.)\d+\.", r"\1*.", name) + f"#{x.shape[1]}"
        self.keys[name] = group
        if group not in self.stats:
            self.stats[group] = _Stats(group, x)
        value = self.stats[group]
        if value.total.device != x.device:
            value.move(x.device)
        value.add(x, int(self.dev))

    def release(self):
        for stat in self.stats.values():
            if stat.total.is_cuda:
                stat.move("cpu")

    def write(self, work, generation):
        files = {}
        self.release()
        for group, stats in self.stats.items():
            data = stats.result()
            if data is None:
                continue
            key = hashlib.sha256((generation+group).encode()).hexdigest()
            path = _path(work, "act-" + key + ".npz")
            _arrays(path, **data)
            files[group] = (path.name, _digest(path))
        return {k: files[group] for k, group in self.keys.items() if group in files}


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _arrays(path, **data):
    disk_guard.check(path.parent)
    tmp = _path(path.parent, path.name + ".new")
    with tmp.open("wb") as out:
        np.savez(out, **data)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def _tokenizer(folder, work):
    for parent in (folder, folder/"tokenizer-compat"):
        path = parent / "tokenizer.json"
        if path.is_file() and path.resolve() == path:
            return parent
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    backend = getattr(tok, "backend_tokenizer", None)
    if not backend:
        raise GraphUnavailable("No local tokenizer.json or fast tokenizer backend")
    path = _path(work, "tokenizer.json")
    backend.save(str(path))
    return work


def _inputs(directory, tokenizer_hash, work):
    from .quant_plus_mix import collect_mix
    cache = ROOT/"cache"/"gsq-plus"
    if cache.resolve() != cache:
        raise ValueError("Invalid public calibration cache")
    cache.mkdir(parents=True, exist_ok=True)
    # Native tokenizer IDs only. The Gemma-only chat delimiters used by
    # quant_capture.mix must not be copied into another architecture.
    ids, _, order, _, sources, _, _ = collect_mix(
        directory, cache, tokenizer_hash, TRAIN + DEV, "GSQ · portable sensitivity")
    if ids.shape != (TRAIN + DEV, LENGTH) or ids.dtype != np.dtype("<i4"):
        raise ValueError("Incomplete portable calibration data")
    if len({hashlib.sha256(row).digest() for row in ids}) != len(ids):
        raise ValueError("Repeated train/held-out calibration rows")
    tokens = _path(work, "portable-tokens.npz")
    _arrays(tokens, train=ids[:TRAIN], validation=ids[TRAIN:])
    return torch.from_numpy(ids).long(), dict(
        recipe=RECIPE, sources=sources, windows=dict(Counter(order[:TRAIN])),
        validation_windows=dict(Counter(order[TRAIN:])), train_tokens=TRAIN*LENGTH,
        validation_tokens=DEV*LENGTH, token_sha256=hashlib.sha256(ids).hexdigest(),
        sequence_length=LENGTH, tokenizer=tokenizer_hash, framing="raw")


def calibration_rows(work):
    """Return disjoint train/held-out token matrices, verified against capture."""
    manifest = _path(work, "portable-capture.json")
    meta = json.loads(manifest.read_bytes())
    if meta["info"]["recipe"] != RECIPE:
        raise ValueError("Wrong activation capture recipe")
    with np.load(_path(work, "portable-tokens.npz"), allow_pickle=False) as archive:
        train, valid = archive["train"], archive["validation"]
    if (train.shape != (TRAIN, LENGTH) or valid.shape != (DEV, LENGTH)
            or any(a.dtype != np.dtype("<i4") for a in (train, valid))):
        raise ValueError("Wrong portable calibration dimensions")
    digest = hashlib.sha256(train)
    digest.update(valid)
    if digest.hexdigest() != meta["info"]["token_sha256"]:
        raise ValueError("Portable calibration has changed")
    return torch.from_numpy(train).long(), torch.from_numpy(valid).long()


def _tick(done, total, job):
    quant_resume.progress(phase="Cal", done=done, total=total)
    if job:
        disk_guard.check(job.folder)
    if done == total or done % max(1, total//100) == 0:
        print(f"GSQ · BF16 activation capture {done}/{total}", flush=True)


def _qwen_sweep(runtime, ids, collector, batch, job):
    """Reuse one Qwen4 block over a bounded slab, including the paged PLE."""
    from .qwen4_stream import forward_layer
    from .quant_sampling import GIB, host_room
    width = runtime.config.hidden_size * runtime.config.hc_count
    room = max(0, host_room(80) - 3*GIB)
    windows = max(batch, min(len(ids), room // (2*ids.shape[1]*width)))
    slabs = [(a, min(a+windows, stop)) for start, stop in ((0, TRAIN), (TRAIN, len(ids)))
             for a in range(start, stop, windows)]
    device = runtime.device
    layers = runtime.blocks
    for index, (a, b) in enumerate(slabs):
        collector.dev = a >= TRAIN
        rows = ids[a:b]
        embed = runtime.store.entries[runtime.embedding].load(
            torch.device("cpu"), torch.bfloat16, None)
        hidden = torch.empty((len(rows), rows.shape[1], width), dtype=torch.bfloat16)
        for offset in range(0, len(rows), batch):
            s = slice(offset, offset + batch)
            hidden[s] = embed[rows[s]].repeat(1, 1, runtime.config.hc_count)
        del embed
        for layer_no, layer in enumerate(layers):
            with runtime._page(layer, collector):
                for offset in range(0, len(rows), batch):
                    s = slice(offset, offset+batch)
                    mask = torch.ones_like(rows[s], device=device)
                    pos = torch.arange(mask.size(1), device=device).expand_as(mask)
                    hidden[s].copy_(forward_layer(runtime.model, layer, hidden[s].to(device),
                                                  {"input_ids": rows[s]}, mask, pos))
            collector.release()
            _tick(index*len(layers)+layer_no+1, len(slabs)*len(layers), job)
        del hidden


def _sweep(runtime, ids, collector, job):
    from .quant_sampling import GIB, device_room
    batch = 1
    if runtime.device.type == "cuda":
        batch = 4 if device_room(runtime.device) >= 12*GIB else 1
    if runtime.is_qwen4:
        _qwen_sweep(runtime, ids, collector, batch, job)
        return
    # A complete forward preserves inter-block side inputs, hybrid masks and
    # recurrent state that decoder-only manual replay could silently lose.
    maximum = getattr(runtime.config, "max_position_embeddings", LENGTH)
    width = int(maximum or LENGTH)
    if width < 1:
        raise GraphUnavailable("Invalid maximum position count")
    for start, stop in ((0, TRAIN), (TRAIN, len(ids))):
        collector.dev = start >= TRAIN
        for i in range(start, stop, batch):
            end = min(i+batch, stop)
            for offset in range(0, LENGTH, width):
                runtime.forward(ids[i:end, offset:offset+width], collector)
            _tick(end, len(ids), job)
        collector.release()


def _cached(work, identity):
    path = _path(work, "portable-capture.json")
    if not path.exists():
        return None
    data = json.loads(path.read_bytes())
    if data.get("identity") != identity:
        return None
    calibration_rows(work)
    result, checked = {}, {}
    for name, (filename, checksum) in data["files"].items():
        if not re.fullmatch("act-[0-9a-f]{64}\\.npz", filename):
            raise ValueError("Unsafe activation cache file")
        file = _path(work, filename)
        if file not in checked:
            checked[file] = _digest(file)
        if checked[file] != checksum:
            raise ValueError(f"Activation cache checksum mismatch for {name}")
        result[name] = file
    return result, data["info"]


@torch.inference_mode()
def capture(folder, store, work, tokenizer_hash, mode, percent, job):
    """Shared first-pass sensitivity, independent of later optimization budgets."""
    folder, work = Path(folder), Path(work)
    if work.resolve() != work:
        raise ValueError("Unsafe activation directory")
    work.mkdir(parents=True, exist_ok=True)
    try:
        directory = _tokenizer(folder, work)
    except (ValueError, OSError, ImportError, NotImplementedError) as exc:
        return {}, dict(recipe=RECIPE, available=False, reason=f"Tokenizer: {exc}")
    token_file = _path(directory, "tokenizer.json")
    fingerprint = _digest(token_file)
    identity = dict(signature=store.signature, tokenizer=tokenizer_hash,
                    tokenizer_sha256=fingerprint, recipe=RECIPE)
    fresh = job and "--fresh-measurements" in job.state["args"]
    if not fresh or job.state.get("portable_capture") == identity:
        saved = _cached(work, identity)
        if saved is not None:
            print(f"GSQ · reused BF16 activations for {len(saved[0])} tensors", flush=True)
            return saved
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        runtime = StreamingModel(folder, store, device)
    except (ValueError, KeyError, AttributeError, ImportError, NotImplementedError) as exc:
        return {}, dict(recipe=RECIPE, available=False, reason=f"Text graph: {exc}")
    data_key = hashlib.sha256((tokenizer_hash+fingerprint).encode()).hexdigest()
    ids, info = _inputs(directory, data_key, work)
    collector = _Collector()
    with runtime:
        _sweep(runtime, ids, collector, job)
    for key, (_, names) in runtime.stacks.items():
        if key in collector.keys:
            group = collector.keys.pop(key)
            for row in names:
                for name in row:
                    collector.keys[name] = group
    if not collector.keys:
        return {}, dict(recipe=RECIPE, available=False, reason="No observed linear inputs")
    files = collector.write(work, hashlib.sha256(json.dumps(identity).encode()).hexdigest())
    info.update(available=bool(files), tensors=len(files), groups=len(collector.stats),
                device=device.type, heldout="disjoint windows", max_sample_rows=SAMPLES)
    if not files:
        info.update(reason="No projection had both training and validation activations")
    _json(_path(work, "portable-capture.json"), dict(identity=identity, files=files, info=info))
    if job:
        job.save("GSQ activation capture", portable_capture=identity)
    return {name: _path(work, value[0]) for name, value in files.items()}, info
