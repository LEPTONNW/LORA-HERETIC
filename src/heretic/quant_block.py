# SPDX-License-Identifier: AGPL-3.0-or-later
"""Final block refinement on a private GGUF, supervised by the source BF16 block."""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import torch
from torch.nn.functional import linear
from torch.utils.checkpoint import checkpoint

from .quant_gumbel import SEED, CodeSearch, Transfers, storage
from .quant_memory import MIB, run_bounded

# GGML block layout. Q4_K's minimum and scale must move together.
SCALES = {"IQ1_S": (0,), "IQ1_M": (), "IQ2_XXS": (0,), "Q2_K": (-4,-2), "IQ4_XS": (0,),
          "IQ2_XS": (0,), "IQ2_S": (0,), "IQ3_XXS": (0,), "IQ3_S": (0,),
          "Q4_0": (0,), "Q5_0": (0,), "Q8_0": (0,), "Q4_K": (0, 2), "Q6_K": (-2,)}
NAMES = {"q": "self_attn.q_proj.weight", "k": "self_attn.k_proj.weight",
         "v": "self_attn.v_proj.weight", "o": "self_attn.o_proj.weight",
         "gate": "mlp.gate_proj.weight", "up": "mlp.up_proj.weight",
         "down": "mlp.down_proj.weight"}
TRAIN = 4
VALID = 2
STEPS = 32
LEGACY_STEPS = 8
BALANCED_STEPS = 8
BALANCED_WINDOWS = 8


@dataclass
class Packed:
    data: np.ndarray
    kind: object
    shape: tuple
    width: int

    @classmethod
    def from_tensor(cls, t, shape, sizes):
        width, size = sizes[t.tensor_type]
        if (t.tensor_type.name not in SCALES or shape[1] % width
                or math.prod(shape) != t.n_elements or t.data.dtype != np.uint8
                or math.prod(shape) // width * size != t.data.nbytes):
            raise ValueError(f"Unsupported joint weight layout: {t.name}")
        data = t.data.reshape(shape[0], shape[1] // width, size)
        return cls(data, t.tensor_type, tuple(shape), width)

    def decode(self):
        from .quant_repair import _unpack
        return _unpack(self.data, self.kind, self.shape, 1., device="cpu")

    def materialize(self, device):
        if device.type == "cuda":
            from .quant_cuda import decode
            decoded = decode(self.data, self.kind, self.shape, device)
            if decoded is not None:
                return decoded
        return self.decode().to(device)

    def scaled(self, gain):
        if tuple(gain.shape) != self.data.shape[:2]:
            raise ValueError("GGML scale count mismatch")
        data = self.data.copy()
        if self.kind.name == "IQ1_M":
            # The high nibble of each of four words carries part of one FP16 scale.
            words = data[...,48:56].view("<u2")
            shift = np.array([12,8,4,0],dtype=np.uint16)
            bits = np.bitwise_or.reduce((words & 0xf000) >> shift,axis=-1)
            scale = bits.view("<f2").astype(np.float32) * gain.detach().cpu().numpy()
            adjusted = scale.astype("<f2")
            if not np.isfinite(adjusted).all():
                raise ValueError("Non-finite IQ1_M scale")
            words[:] = (words & 0xfff) | ((adjusted.view("<u2")[...,None] << shift) & 0xf000)
        for offset in SCALES[self.kind.name]:
            j = offset % data.shape[-1]
            scale = data[..., j:j+2].view("<f2")[..., 0]
            adjusted = (scale.astype(np.float32) * gain.detach().cpu().numpy()).astype("<f2")
            if not np.isfinite(adjusted).all():
                raise ValueError("Non-finite GGML scale")
            scale[:] = adjusted
        return Packed(data, self.kind, self.shape, self.width)


@torch.no_grad()
def lion_step(params, moments, lr):
    # One step after every complete accumulation, including all shards.
    for name, p in params.items():
        g, m = p.grad, moments[name]
        if g is None or not torch.isfinite(g).all():
            raise ValueError(f"Missing or invalid gradient: {name}")
        p.add_(torch.lerp(m, g, .1).sign_(), alpha=-lr).clamp_(.95, 1.05)
        m.lerp_(g, .05)
        p.grad = None


def fit_scales(block, index, base, scale_gains, cohort, targets, contexts, public, device, parts, late):
    """Two independent Lion updates on the original codes, before any Gumbel draw."""
    from . import quant_high as hq
    from .quant_block_guard import SCALE_STEPS
    from .quant_plus_state import check_pause

    frozen = {k:v.detach() for k,v in base.items()}
    params = {k:torch.ones_like(v, device=base[k].device, requires_grad=True)
              for k,v in scale_gains.items()}
    moments = {k:torch.zeros_like(v) for k,v in params.items()}
    budget = public.plan.budget
    for step in range(SCALE_STEPS):
        start, _, offset, lengths = budget.cohort(step)
        if start:
            raise ValueError("Scale-only training requires the first calibration cohort")
        for j,n in enumerate(lengths):
            check_pause()
            i = offset+j
            mid, y = forward(block, cohort[i].to(device), frozen, params, *contexts[i], parts)
            ref_mid, ref = (t.to(device) for t in targets[i])
            loss = (nmse(y[:,:n], ref[:,:n]) + .25*nmse(mid[:,:n], ref_mid[:,:n])) * (n/sum(lengths))
            if j == 0 and public.output.due(index, step+1):
                loss = loss + hq.DISTILL * public.output.loss(y, index, step+1, parts)
            loss.backward()
            del mid, y, ref_mid, ref, loss
        rate = .003 * (1 - .75*step/(SCALE_STEPS-1))
        lion_step(params, moments, rate*(hq.TAIL_LR if late else 1.))
        if late:
            with torch.no_grad():
                for gain in params.values():
                    gain.clamp_(1-hq.TAIL_BOUND, 1+hq.TAIL_BOUND)
    with torch.no_grad():
        for name, gain in params.items():
            scale_gains[name].copy_(gain)


def _slices(n, parts):
    step = math.ceil(n / parts)
    return (slice(start, min(n, start+step)) for start in range(0, n, step))


def _expand(span, width):
    return slice(span.start * width, span.stop * width)


def _sum(fn, x, count, parts):
    if parts == 1:
        return fn(x, slice(0, count))
    # Each part has the same input. Only the complete projection goes through
    # the residual/norm. Recompute one part at a time in backward.
    total = None
    for span in _slices(count, parts):
        if torch.is_grad_enabled():
            value = checkpoint(partial(fn, span=span), x, use_reentrant=False,
                               preserve_rng_state=False)
        else:
            value = fn(x, span)
        total = value.float() if total is None else total + value.float()
    return total.to(x.dtype)


def forward(block, x, matrices, gains, angles, mask, parts):
    from transformers.models.gemma4.modeling_gemma4 import (
        apply_rotary_pos_emb, eager_attention_forward,
    )

    attn = block.self_attn
    hd = attn.head_dim
    group = attn.num_key_value_groups
    kv = matrices["k"].shape[0] // hd

    def weight(name, span):
        w = matrices[name]
        axis = 1 if name in ("o", "down") else 0
        sl = (slice(None), span) if axis else (span, slice(None))
        tile = w[sl].to(x.device)
        if gains is not None:
            width = w.shape[1] // gains[name].shape[1]
            if axis:
                if span.start % width or span.stop % width:
                    # Some KV-head spans share a scale across the shard boundary.
                    # Use the original column indices so both gradients reach it.
                    col = torch.arange(span.start, span.stop, device=gains[name].device)
                    local = gains[name].index_select(1, col // width)
                    return (tile * local.to(x.device)).to(x.dtype)
                sl = (slice(None), slice(span.start // width, span.stop // width))
            gain = gains[name][sl].to(x.device)
            tile = (tile.reshape(*gain.shape, width) * gain[..., None]).reshape_as(tile)
        return tile.to(x.dtype)

    def attention(v, span):
        qs = _expand(span, group * hd)
        ks = _expand(span, hd)
        shape = (*v.shape[:-1], -1, hd)
        query = linear(v, weight("q", qs)).view(shape)
        key = linear(v, weight("k", ks)).view(shape)
        # Full-attention Gemma 4 reuses the raw K projection before norm/RoPE.
        value = linear(v, weight("v", ks)).view(shape) if "v" in matrices else key
        q = apply_rotary_pos_emb(attn.q_norm(query), *angles, unsqueeze_dim=2)
        k = apply_rotary_pos_emb(attn.k_norm(key), *angles, unsqueeze_dim=2)
        args = q.transpose(1, 2), k.transpose(1, 2), attn.v_norm(value).transpose(1, 2)
        if isinstance(mask, LongAttention):
            out = mask.apply(*args, scale=attn.scaling)
        else:
            out, _ = eager_attention_forward(attn, *args, mask, scaling=attn.scaling)
        return linear(out.flatten(2), weight("o", qs))

    def mlp(v, span):
        rows = _expand(span, 256)
        gate = block.mlp.act_fn(linear(v, weight("gate", rows)))
        return linear(gate * linear(v, weight("up", rows)), weight("down", rows))

    attn_out = _sum(attention, block.input_layernorm(x), kv, parts)
    mid = x + block.post_attention_layernorm(attn_out)
    mlp_out = _sum(mlp, block.pre_feedforward_layernorm(mid), matrices["gate"].shape[0] // 256, parts)
    return mid, (mid + block.post_feedforward_layernorm(mlp_out)) * block.layer_scalar


def nmse(x, target):
    return ((x.float()-target.float()).square().mean(-1)
            / target.float().square().mean(-1).clamp_min(1e-12)).mean()


@dataclass(frozen=True)
class LongAttention:
    """Single continuous sequence. Limit both attention tiles and saved activations."""
    window: int | None
    tile: int = 256

    def apply(self, q, k, v, *, scale):
        from torch.nn.functional import scaled_dot_product_attention as sdpa

        # 512-wide global heads need a bounded path even without flash kernels.
        def attend(query, key, value):
            width = key.size(2)
            row = torch.arange(width-query.size(2), width, device=query.device)
            distance = row[:, None] - torch.arange(width, device=query.device)
            allowed = distance >= 0
            if self.window is not None:
                allowed &= distance < self.window
            return sdpa(query, key, value, attn_mask=allowed, scale=scale,
                        enable_gqa=query.size(1) != key.size(1))

        pieces = []
        for start in range(0, q.size(2), self.tile):
            end = min(q.size(2), start+self.tile)
            left = max(0, start+1-self.window) if self.window else 0
            args = q[:, :, start:end], k[:, :, left:end], v[:, :, left:end]
            if torch.is_grad_enabled():
                y = checkpoint(attend, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                y = attend(*args)
            pieces.append(y)
        return torch.cat(pieces, dim=2).transpose(1, 2).contiguous()


def _context(config, index, state, positions, segments, device, *, spans=None, cache=None):
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4TextDecoderLayer, Gemma4TextRotaryEmbedding,
    )
    with torch.device("meta"):
        block = Gemma4TextDecoderLayer(config, index)
    # Projection modules stay on meta. The explicit functional calls above
    # stream their matrices separately from the tiny frozen layer state.
    rest = {k: v.to(device) for k, v in state.items() if k not in NAMES.values()}
    missing, extra = block.load_state_dict(rest, strict=False, assign=True)
    if (set(missing) != set(NAMES.values()).intersection(state) or extra
            or block.enable_moe_block or block.hidden_size_per_layer_input
            or config.attention_bias or config.num_kv_shared_layers
            or (spans is None and segments.shape[1] > config.sliding_window)
            or block.mlp.intermediate_size % 256):
        raise ValueError("Expected Gemma 4 dense unshared decoder layers")
    block.eval().requires_grad_(False)
    # A replay has fixed positions, segments, layout and device. Only the
    # attention type varies. Never share these across independent cohorts.
    if cache is not None and config.layer_types[index] in cache:
        return block, cache[config.layer_types[index]]
    rope = Gemma4TextRotaryEmbedding(config, device=device)
    rows = []
    if spans is None:
        spans = [slice(i,i+1) for i in range(len(positions))]
    # Single-document windows share both the mask and rotary embeddings.
    # Reuse only exact position/segment matches. Packed chats keep their resets.
    contexts = {}
    for span in spans:
        pos, seg = positions[span].reshape(-1), segments[span].reshape(-1)
        length = len(pos)
        key = (pos.cpu().numpy().tobytes(), seg.cpu().numpy().tobytes())
        if key in contexts:
            rows.append(contexts[key])
            continue
        if length > config.sliding_window or length > 1024:
            if not bool((seg == seg[0]).all()):
                raise ValueError("Long GSQ sequences cannot merge independent chats")
            window = config.sliding_window if block.self_attn.is_sliding else None
            marker = torch.empty(0, device=device, dtype=torch.bfloat16)
            angles = rope(marker, pos[None].to(device), config.layer_types[index])
            contexts[key] = angles, LongAttention(window)
            rows.append(contexts[key])
            continue
        seg = seg.to(device)
        causal = torch.ones((length, length), device=device, dtype=torch.bool).triu(1)
        blocked = causal | (seg[:, None] != seg[None, :])
        mask = torch.zeros_like(blocked, dtype=torch.bfloat16)
        mask.masked_fill_(blocked, torch.finfo(mask.dtype).min)
        angles = rope(mask, pos[None].to(device), config.layer_types[index])
        contexts[key] = angles, mask[None, None]
        rows.append(contexts[key])
    if cache is not None:
        cache[config.layer_types[index]] = rows
    return block, rows


@dataclass
class Streams:
    teacher: torch.Tensor
    student: torch.Tensor
    positions: torch.Tensor
    segments: torch.Tensor
    train: int  # Number of in-memory training windows, excluding held-out rows.
    public: object = None  # HQ+ keeps only validation rows here.
    single_pass: bool = False
    guarded: bool = False
    compare_full: bool = False

    @property
    def accumulation(self):
        return TRAIN if self.public else min(TRAIN, self.train)

    def batch(self, step):
        width = self.accumulation
        if self.single_pass:
            return tuple(range(step * width, min((step + 1) * width, self.train)))
        return tuple((step * width + j) % self.train for j in range(width))


def sizing(config, index, packed, rows):
    """Conservative estimate for one live backward plus persistent windows."""
    width = config.hidden_size
    n, length = rows.positions.shape
    heads = config.num_attention_heads
    spec = config.per_layer_config[index]
    units = (spec.num_key_value_heads, config.intermediate_size // 256)
    count = sum(math.prod(v.shape) for v in packed.values())
    scales = sum(math.prod(v.shape) // v.width for v in packed.values())
    # Include the tiled Gumbel scratch and two 32 MiB transfer buffers.
    fixed = (768*MIB + n*length*(2*length + 4*spec.head_dim) + min(n, TRAIN+VALID)*length*width*8
             + length*width*22 + scales*16)
    # Source and student projections are not resident simultaneously. Allow
    # for FP32 base, BF16 linear weights and layer-local gradient temporaries.
    # One decoded FP32 matrix and its adjoint, plus per-shard workspace.
    # The logits, Lion state and BF16 tables are accounted separately by storage().
    variable = count*9 + heads*length*length*8 + length*config.intermediate_size*10
    if getattr(rows.public, "plan", None) is not None:
        # One 16K backward, tiled attention, one frozen suffix layer and head
        # slice. The other residuals and full vocabulary references stay on CPU.
        longest = length * 16
        fixed = 2048*MIB + longest*width*22 + scales*16 + count*2
        variable = (count*9 + heads*longest*256*8 + longest*config.intermediate_size*10
                    + longest*heads*spec.head_dim*16)
    if rows.public:
        # Replaying a cohort uses at most a plain and a packed-chat context.
        fixed += count*2 + 4*length**2 + 8*length*spec.head_dim + 128*MIB
    return fixed, variable, units


def guard_block_rows(index, state, packed, proposed, device, *, cap=None):
    """Filter the chosen Lion proposal on the same local split before propagation."""
    import dense31 as d
    import iq31 as iq
    from safetensors import safe_open
    from .quant_codes import read_ids
    from .quant_block_guard import trim_rows
    from .quant_joint import choose_rows
    from .quant_measure import tile_size
    from .quant_repair import _unpack

    device = torch.device(device)

    def unpack_rows(data, kind, shape):
        if device.type == "cuda":
            from .quant_cuda import decode
            values = decode(data, kind, shape, device)
            if values is not None:
                return values
        return _unpack(data, kind, shape, 1., device=device)

    kept, changes = {}, {}
    with safe_open(d.capture_name(index), framework="pt", device="cpu") as capture:
        for name, p in proposed.items():
            base = packed[name]
            key = NAMES[name]
            branch = d.group(key)
            x, h, z = iq.imp_x({k:capture.get_tensor(k).to(device)
                                for k in (branch, branch+"_ms")}, branch)
            kept[name] = changes[name] = 0
            costs = np.zeros(p.shape[0], dtype=np.int64)
            benefits = np.zeros(p.shape[0], dtype=np.float64)
            total = 0
            tile = tile_size(p.shape[1])
            for start in range(0,p.shape[0],tile):
                old = base.data[start:start+tile]
                new = p.data[start:start+tile]
                shape = (len(old),p.shape[1])
                before = unpack_rows(old,p.kind,shape)
                after = unpack_rows(new,p.kind,shape)
                use, initial, final = choose_rows(state[key][start:start+tile].to(device).float(),
                                                   before, after, h, z, x[iq.SAMPLES:])
                mask = use.cpu().numpy()
                new[~mask] = old[~mask]
                kept[name] += int(mask.sum())
                def ids(data):
                    return read_ids(data.reshape(-1,data.shape[-1]), p.kind.name)
                different = ids(old) != ids(new)
                total += different.size
                costs[start:start+len(old)] = different.reshape(len(old), -1).sum(1)
                if cap is not None:
                    benefits[start:start+len(old)] = (initial-final).detach().float().cpu().numpy()
                del before, after
            if cap is not None:
                kept[name] -= trim_rows(base.data, p.data, costs, benefits, total * cap // 100)
            changes[name] = int(costs.sum())
            del x, h, z
    return kept, changes


def compare_block(index, state, packed, proposed, device, before, best, changes, evaluate,
                  *, cap=None, scales=None, scale_gains=None, raw_scales=None):
    """Only independent row-validated payloads may advance the residual stream."""
    from .quant_block_guard import scale_bytes, scale_candidate

    filtered = {k: replace(p, data=p.data.copy()) for k, p in proposed.items()}
    kwargs = {} if cap is None else dict(cap=cap)
    kept, filtered_changes = guard_block_rows(index, state, packed, filtered, device, **kwargs)
    row_score = evaluate(filtered) if any(kept.values()) else before
    info = dict(original=before, full=best, rows=row_score, filtered_rows=kept,
                raw_changed_codes=sum(changes.values()), code_cap_pct=cap)
    zero = dict.fromkeys(packed, 0)
    if scales is not None:
        plain = ({k:p.scaled(scale_gains[k]) for k,p in packed.items()}
                 if scale_gains else scale_candidate(packed, proposed))
        if raw_scales is not None:
            raw_scales.update({k:scale_bytes(p) for k,p in plain.items()})
        accepted, delta = guard_block_rows(index, state, packed, plain, device)
        if any(delta.values()):
            raise ValueError("Scale-only proposal changed GGML indices")
        score = evaluate(plain) if any(accepted.values()) else before
        info.update(scale_only=score, scale_rows=accepted)
        scales.update(plain)
        if any(accepted.values()) and score < before and score <= row_score:
            return plain, score, zero, dict(info, selected="scale_only")
    if row_score < before:
        return filtered, row_score, filtered_changes, dict(info, selected="rows")
    return None, before, zero, dict(info, selected="original")


def _lion_input(job, index, packed, steps):
    """Hash only on pause or resume, before any proposed row is committed."""
    state = job.state
    identity = [state.get("joint_input"), state.get("stream_hash"), state.get("block_data"),
                state.get("joint_guard"),
                index, steps, SEED]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode())
    for name, matrix in sorted(packed.items()):
        layout = [name, matrix.kind.name, list(matrix.shape), matrix.width, matrix.data.nbytes]
        digest.update(json.dumps(layout).encode())
        digest.update(memoryview(matrix.data).cast("B"))
    return digest.hexdigest()


def _resume_lion(job, index, packed, steps):
    if not job:
        return False
    pending = job.state.get("plus_progress")
    if not pending:
        return False
    # On legacy checkpoints the sealed parent, schedule and layer are still
    # checked by the caller and restore(). Newly saved states also bind the
    # exact packed bytes and residual-stream identity, not merely tensor shapes.
    if ("input_sha256" in pending and
            pending["input_sha256"] != _lion_input(job, index, packed, steps)):
        print(f"GSQ · block {index+1} · 입력 가중치 변경 · Lion 초기화", flush=True)
        return False
    return True


def fit(config, index, state, packed, rows, device, parts, *, steps=STEPS, gpu_bytes=None):
    """Return a proposed CPU payload. An OOM here never edits the mmap or input streams."""
    from . import quant_plus_state as pause
    public = rows.public
    budget = public.calibration.budget if public else None
    checkpoint_job = public.calibration.job if public else None
    high = getattr(public, "plan", None)
    layout = public.layout if high else None
    late = False
    if high:
        from . import quant_high as hq
        late = index >= config.num_hidden_layers - hq.TAIL
    factor = hq.TAIL_LR if late else 1.
    block, contexts = _context(config, index, state, rows.positions, rows.segments, device,
                               spans=layout)
    host = torch.device("cpu") if parts > 1 else device
    # Keep long calibration streams off the GPU. Only the current window and
    # its teacher outputs have to participate in the live autograd graph.
    stream_device = torch.device("cpu") if rows.train > TRAIN or high else device
    if high and gpu_bytes is None and parts == 1 and device.type == "cuda":
        from .quant_sampling import device_room
        fixed, variable, _ = sizing(config, index, packed, rows)
        if device_room(device) > fixed + variable + storage(packed) + 4*rows.student.nbytes:
            stream_device = device
    inputs = rows.student.to(stream_device)
    teacher = rows.teacher.to(stream_device)
    original = {k: state[v].to(host) for k, v in NAMES.items() if v in state}
    valid_pages = layout[-1].stop if high else VALID
    valid_split = (rows.train == 0 and len(inputs) == valid_pages and steps == budget.steps
                   if public else 0 < rows.train < len(inputs))
    if set(original) != set(packed) or not valid_split or steps < 1:
        raise ValueError("Incomplete layer or calibration split")

    def run(x, i, weights, gains=None):
        sample = hq.view(x, layout[i]) if high else x[i:i+1]
        return forward(block, sample.to(device), weights, gains, *contexts[i], parts)

    with torch.no_grad():
        targets = [tuple(y.to(stream_device) for y in run(teacher, i, original))
                   for i in range(len(contexts))]
    del original, teacher
    base = {name: value.materialize(host) for name, value in packed.items()}
    gains = {name: torch.ones(v.data.shape[:2], device=host, requires_grad=True)
             for name, v in packed.items()}
    moments = {k: torch.zeros_like(p) for k, p in gains.items()}

    @torch.no_grad()
    def evaluate(weights, scales=None, *, by_length=None):
        loss = [nmse(run(inputs, i, weights, scales)[1], targets[i][1].to(device))
                for i in range(rows.train, len(contexts))]
        scores = torch.stack(loss)
        value = float(scores.mean())
        if by_length is not None:
            sizes = [str((s.stop-s.start)*inputs.shape[1]) for s in layout]
            for length in sorted(set(sizes), key=int):
                by_length[length] = float(scores[[i for i,n in enumerate(sizes) if n == length]].mean())
        if not math.isfinite(value):
            raise ValueError("Invalid block NMSE")
        return value

    before_lengths = {} if high else None
    before = best = evaluate(base, by_length=before_lengths)
    proposed, best_step = None, 0
    changes = dict.fromkeys(packed, 0)
    trials = []
    seed = SEED + index * (1_000_000 if public else 10000)
    window_count = budget.windows if public else rows.train
    accum = rows.accumulation
    if rows.single_pass and (public or steps != math.ceil(rows.train/accum)):
        raise ValueError("Invalid single-pass joint schedule.")
    path = "RAM → GPU" if gpu_bytes is not None else str(device)
    sampling = (f"≤{steps} steps · 1K/4K/8K/16K · {len(layout)} dev" if high else
                f"{steps} steps · {rows.train} draws" if rows.single_pass
                else f"{steps} × {accum} draws")
    print(f"GSQ · block {index+1}/{config.num_hidden_layers} · {path} × {parts} · "
          f"Gumbel · {sampling} · {window_count} windows · building code tables", flush=True)
    transfers = Transfers(device, gpu_bytes is not None)
    try:
        search = CodeSearch(packed, device, transfers, gpu_bytes=gpu_bytes)
        search.initialize({k: state[NAMES[k]] for k in packed})
        code_info = search.metadata()
        for w in base.values():
            w.requires_grad_(True)
        completed = 0
        group_start = -1
        cohort = targets_public = ctx = None
        groups = (gains, moments, search.logits, search.moments)
        scale_gains = {}
        scale_minimum, scale_step = None, 0
        if high:
            # Keep only one gain per GGML block, in the same durable Lion slot.
            scale_gains = {k:torch.ones_like(v, device="cpu") for k,v in gains.items()}
            groups += (scale_gains,)
        saved = proposed = None
        if _resume_lion(checkpoint_job, index, packed, steps):
            saved, proposed = pause.restore(checkpoint_job, index, groups, packed)
        distillation = []
        if saved:
            if high:
                if saved.get("high_signature") != high.signature:
                    raise ValueError("High GSQ optimizer data changed on resume")
                distillation = list(saved["distillation"])
                from .quant_block_guard import SCALE_STEPS
                scale_minimum, scale_step = saved["scale_minimum"], saved["scale_step"]
                if scale_step != SCALE_STEPS or not math.isfinite(scale_minimum):
                    raise ValueError("Incompatible scale-only optimizer checkpoint")
            completed = saved["step"]
            if not 0 <= completed <= steps:
                raise ValueError("Invalid GSQ+ step")
            best, best_step, changes = saved["best"], saved["best_step"], saved["changes"]
            trials = list(saved["trials"])
        # Preserve the old two-step checks on previous recipes. New mixed
        # jobs record all 32-sequence checks, including the last partial span.
        stride = budget.interval if high else max(2, 2*math.ceil(steps/256)) if public else 2
        validation_every = stride if high else 2
        minimum = saved.get("minimum") if saved else None
        with (torch.enable_grad(), pause.reserve(checkpoint_job, groups, packed),
              pause.pausable(checkpoint_job is not None)):
            try:
                for k in range(completed+1, steps + 1):
                    if high and hq.plateau(trials, before):
                        break
                    phase = (k - 1) / max(steps - 1, 1)
                    temperature = 1.1 * (.22 / 1.1)**phase
                    if public:
                        start, count, offset, lengths = budget.cohort(k-1)
                        if group_start != start:
                            cohort = targets_public = ctx = None
                            with torch.no_grad():
                                cohort, targets_public, ctx = public.load(
                                    config, index, state, block, start, count, device, parts)
                            group_start = start
                        batch = range(offset, offset+len(lengths))
                    else:
                        batch = rows.batch(k-1)
                        lengths = (inputs.shape[1],)*len(batch)
                    if high and k == 1:
                        from .quant_block_guard import SCALE_STEPS
                        fit_scales(block, index, base, scale_gains, cohort, targets_public, ctx,
                                   public, device, parts, late)
                        with torch.no_grad():
                            for name, p in packed.items():
                                base[name].copy_(p.scaled(scale_gains[name]).materialize(host))
                            scale_minimum, scale_step = evaluate(base), SCALE_STEPS
                        print(f"GSQ · block {index+1} · fixed codes · scale-only {scale_step}/{SCALE_STEPS}"
                              f" · validation NMSE {scale_minimum:.6g}", flush=True)
                    for j, i in enumerate(batch):
                        pause.check_pause()
                        draw_seed = seed + (k - 1) * accum + j
                        search.draw(base, temperature, draw_seed)
                        if high:
                            mid, output = forward(block, cohort[i].to(device), base, gains, *ctx[i], parts)
                            ref_mid, ref_output = (y.to(device) for y in targets_public[i])
                        elif public:
                            mid, output = forward(block, cohort[i:i+1].to(device), base, gains, *ctx[i], parts)
                            ref_mid, ref_output = (y.to(device) for y in targets_public[i])
                        else:
                            mid, output = run(inputs, i, base, gains)
                            ref_mid, ref_output = (y.to(device) for y in targets[i])
                        n = lengths[j]
                        loss = (nmse(output[:, :n], ref_output[:, :n]) +
                                .25 * nmse(mid[:, :n], ref_mid[:, :n]))
                        loss = loss * (n/sum(lengths))
                        kl_value = None
                        if high and j == 0 and public.output.due(index, k):
                            kl = public.output.loss(output, index, k, parts)
                            kl_value = float(kl.detach())
                            loss = loss + hq.DISTILL * kl
                            del kl
                        loss.backward()
                        del mid, output, loss, ref_mid, ref_output
                        search.backward(base, temperature, draw_seed)
                        if kl_value is not None:
                            distillation.append(dict(step=k, kl=kl_value))
                            print(f"GSQ · block {index+1} · output KL (train) "
                                  f"{k}/{steps} · {kl_value:.6f} nats", flush=True)
                    # Both updates use the same accumulated block loss.
                    lion_step(gains, moments, factor * .003 * (1 - .75 * phase))
                    if late:
                        with torch.no_grad():
                            for gain in gains.values():
                                gain.clamp_(1-hq.TAIL_BOUND, 1+hq.TAIL_BOUND)
                    search.update(factor * .1 * (1 - .5 * phase))
                    if k % validation_every == 0 or k == steps:
                        # Validate deterministic indices and FP16 scales in actual GGML bytes.
                        candidate, changed = search.candidate(packed, gains)
                        with torch.no_grad():
                            for name, p in candidate.items():
                                base[name].copy_(p.materialize(host))
                            breakdown = {} if high else None
                            score = evaluate(base, by_length=breakdown)
                        if minimum is None or score < minimum:
                            minimum = score
                        if k % stride == 0 or k == steps:
                            trials.append(dict(step=k, nmse=score, changed_codes=sum(changed.values())))
                            if high:
                                trials[-1].update(by_length=breakdown, scale_only_nmse=scale_minimum)
                        if high or k % min(stride, 16) == 0 or k in (2, steps):
                            detail = f" · scale-only NMSE {scale_minimum:.6g}" if high else ""
                            print(f"GSQ · block {index+1}/{config.num_hidden_layers} · Lion {k}/{steps} "
                                  f"· raw proposal · changed codes {sum(changed.values()):,} "
                                  f"· validation NMSE {score:.6g}{detail}", flush=True)
                        # Filtering may rescue a proposal whose full score lost.
                        # Test tail bounds on actual filtered bytes. The raw
                        # candidate can lose while its scale-only edit wins.
                        if score < best or (rows.compare_full and rows.guarded and proposed is None):
                            proposed, best, best_step, changes = candidate, score, k, changed
                        del candidate
                    completed = k
                    pause.check_pause()
                    if high and k < steps and k % stride == 0 and hq.plateau(trials, before):
                        print(f"GSQ · block {index+1} · early stop {k}/{steps} · "
                              f"{hq.PATIENCE} validation checks without material improvement", flush=True)
                        break
            except KeyboardInterrupt:
                if checkpoint_job and pause.requested() and completed > (saved["step"] if saved else 0):
                    extra = dict(input_sha256=_lion_input(checkpoint_job, index, packed, steps))
                    if high:
                        extra.update(high_signature=high.signature,
                                     scale_minimum=scale_minimum, scale_step=scale_step,
                                     distillation=[r for r in distillation if r["step"] <= completed])
                    pause.save(checkpoint_job, index, completed, groups, proposed, best=best, best_step=best_step,
                               changes=changes, trials=trials, minimum=minimum, **extra)
                raise
            del search, groups, cohort, targets_public, ctx
    finally:
        transfers.close()
    del transfers, gains, moments
    retained = comparison = scale_record = None
    with torch.no_grad():
        if proposed and rows.guarded and rows.compare_full:
            from .quant_block_guard import CODE_LIMIT, save_scales
            from .quant_codes import SPECS
            limit = CODE_LIMIT
            scales, raw_scales = {}, {}
            blocked = []
            last_lengths = {}

            def evaluate_filtered(filtered):
                for name, p in filtered.items():
                    base[name].copy_(p.materialize(host))
                lengths = last_lengths if high else None
                value = evaluate(base, by_length=lengths)
                if late and not hq.protect_tail(before_lengths, lengths):
                    blocked.append(value)
                    return before
                return value

            proposed, best, changes, comparison = compare_block(
                index, state, packed, proposed, device, before, best, changes, evaluate_filtered,
                cap=limit, scales=scales, scale_gains=scale_gains, raw_scales=raw_scales)
            if high:
                comparison.update(scale_step=scale_step, scale_minimum=scale_minimum)
            if blocked:
                comparison["tail_rejected_nmse"] = blocked
            if high and scales:
                scale_record = save_scales(checkpoint_job, index, scales, raw=raw_scales, original=packed)
                comparison["scale_by_length"] = last_lengths if any(comparison["scale_rows"].values()) else before_lengths
            del scales, raw_scales
            totals = {k: math.prod(p.shape)//SPECS[p.kind.name][1] for k,p in packed.items()}
            if any(changes[k]*100 > limit*n for k,n in totals.items()):
                raise ValueError("GSQ changed-code budget exceeded")
            comparison["total_codes"] = totals
            if comparison["selected"] == "rows":
                retained = comparison["filtered_rows"]
            elif comparison["selected"] == "scale_only":
                retained = comparison["scale_rows"]
                if high:
                    best_step = scale_step
            elif proposed is None:
                best_step = 0
                retained = dict.fromkeys(packed, 0)
        elif proposed and rows.guarded:
            retained, changes = guard_block_rows(index, state, packed, proposed, device)
            for name, p in proposed.items():
                base[name].copy_(p.materialize(host))
            best = evaluate(base)
            if best >= before or not any(retained.values()):
                proposed, best, best_step = None, before, 0
                changes = dict.fromkeys(packed, 0)
                retained = dict.fromkeys(packed, 0)
        for name, p in (proposed or packed).items():
            base[name].copy_(p.materialize(host))
        # Carry only the hard accepted block into the next layer.
        nxt = torch.empty_like(inputs, device="cpu")
        ref = torch.empty_like(nxt)
        after_lengths = {}
        tail_veto = False
        if high:
            best = evaluate(base, by_length=after_lengths)
            if late and proposed and not hq.protect_tail(before_lengths, after_lengths):
                tail_veto = True
                proposed, best, best_step, after_lengths = None, before, 0, before_lengths
                retained = changes = dict.fromkeys(packed, 0)
                for name, p in packed.items():
                    base[name].copy_(p.materialize(host))
                if comparison:
                    comparison.update(selected="original", tail_veto=True)
        for i in range(len(contexts)):
            dst = hq.view(nxt, layout[i]) if high else nxt[i:i+1]
            target = hq.view(ref, layout[i]) if high else ref[i:i+1]
            dst.copy_(run(inputs, i, base)[1])
            target.copy_(targets[i][1])
            targets[i] = None
            if not (torch.isfinite(dst).all() and torch.isfinite(target).all()):
                raise ValueError("Invalid calibration stream")
    total = budget.tokens if public else steps*accum*inputs.shape[1]
    if rows.single_pass:
        total = rows.train * inputs.shape[1]
    draws = math.ceil(total/inputs.shape[1])
    meta = dict(layer=index, projections=list(packed), shared_kv="v" not in packed,
                before_nmse=before, proposed_nmse=minimum, best_step=best_step,
                after_nmse=best, accepted=proposed is not None, validation=trials,
                code_search=dict(code_info, first_seed=seed, draws=draws,
                                 changed_by_projection=changes, changed_codes=sum(changes.values())),
                steps=steps, backward_passes=draws, gradient_accumulation=accum,
                unique_train_tokens=min(total, window_count*inputs.shape[1]),
                processed_train_tokens=total)
    if retained is not None:
        meta["accepted_rows"] = retained
    if scale_record:
        meta["scale_patch"] = scale_record
    if comparison is not None:
        meta["block_comparison"] = comparison
        rate = 100 * sum(changes.values()) / sum(comparison["total_codes"].values())
        print(f"GSQ · block {index+1} · block validation NMSE original {before:.6g} · rows {comparison['rows']:.6g}"
              f" · scale {comparison['scale_only']:.6g} · raw {comparison['full']:.6g}"
              f" · selected {comparison['selected']} · code change {rate:.3f}% · cap {limit}%", flush=True)
    if public:
        meta.update(validation_every=validation_every, history_stride=stride)
        if high:
            tokens, draws, lengths = budget.usage(completed)
            meta["code_search"]["draws"] = draws
            meta.update(steps=completed, max_steps=steps, early_stopped=completed < steps,
                        validation_sequences=len(layout), before_by_length=before_lengths,
                        after_by_length=after_lengths, tail_protected=late, tail_veto=tail_veto,
                        lr_factor=factor, output_kl=distillation, train_sequences=lengths,
                        backward_passes=draws, unique_train_tokens=tokens, processed_train_tokens=tokens)
        if budget.percent is not None:
            meta.update(gsq_percent=budget.percent)
    return proposed, ref, nxt, meta


def run_layer(config, index, state, packed, rows, device, *, force_split=False, safe=False, steps=STEPS):
    attempts = []
    job = partial(fit, config, index, state, packed, rows, steps=steps)
    proposed, ref, nxt, info = run_bounded(job, sizing(config, index, packed, rows), device, attempts,
                                           force_split=force_split, safe=safe, cache_bytes=storage(packed))
    info["attempts"] = attempts
    rows.teacher, rows.student = ref, nxt
    last = attempts[-1]
    peak = max(a.get("device_peak_bytes", 0) for a in attempts)
    print(f"GSQ · joint {index+1}/{config.num_hidden_layers} · {last['device']} × {last['parts']} "
          f"· codes {info['code_search']['changed_codes']} · "
          f"{'RAM → GPU' if info['code_search']['streaming'] else 'resident'} "
          f"· peak {peak/2**30:.2f} GiB · block validation NMSE {info['before_nmse']:.6g} → {info['after_nmse']:.6g}",
          flush=True)
    return proposed, info


@torch.no_grad()
def propagate(config, index, state, packed, rows, device, parts):
    """Carry both residual streams through an untouched layer, without a code bank."""
    layout = getattr(rows.public, "layout", None)
    block, contexts = _context(config, index, state, rows.positions, rows.segments, device,
                               spans=layout)
    host = torch.device("cpu") if parts > 1 else device

    def advance(inputs, weights):
        out = torch.empty_like(inputs, device="cpu")
        for i, ctx in enumerate(contexts):
            if layout:
                from .quant_high import view
                x, dest = view(inputs,layout[i]), view(out,layout[i])
            else:
                x, dest = inputs[i:i+1], out[i:i+1]
            dest.copy_(forward(block, x.to(device), weights, None, *ctx, parts)[1])
            if not torch.isfinite(dest).all():
                raise ValueError("Invalid forward-only residual stream")
        return out

    ref = advance(rows.teacher, {k: state[NAMES[k]].to(host) for k in packed})
    nxt = advance(rows.student, {k: value.materialize(host) for k, value in packed.items()})
    return ref, nxt


def windows(train, valid, positions, segments, *, legacy=False, balanced=False):
    # A resumed pre-rotation stream has only four evenly spaced hidden states.
    if len(train) < TRAIN or len(valid) < VALID:
        raise ValueError("Missing GSQ training or development windows")
    count = min(len(train), BALANCED_WINDOWS) if balanced else TRAIN
    take = (torch.linspace(0, len(train)-1, count).round().long() if legacy or balanced
            else torch.arange(len(train)))
    check = torch.linspace(0, len(valid)-1, VALID).round().long()
    idx = torch.cat([take, check+len(train)])
    return torch.cat([train[take], valid[check]]), positions[idx], segments[idx], idx.tolist()


def mixed_windows(job, balanced, ids, pos, seg):
    """Only replace training windows. Keep original validation positions/masks."""
    info = job.state["joint_calibration"]
    count = sum(info["windows"].values())
    if (info["mode"] != ("balanced" if balanced else "high")
            or info["recipe"] != job.state["joint_recipe"]
            or info["tokens"] != count * ids.shape[1]):
        raise ValueError("Inconsistent joint calibration mode or token count.")
    result = []
    for mixed, previous in zip(job.joint_data, (ids, pos, seg), strict=True):
        training = torch.as_tensor(mixed, dtype=previous.dtype)
        if training.shape != (count, previous.shape[1]):
            raise ValueError("Incomplete joint calibration windows.")
        result.append(torch.cat((training, previous[-VALID:])))
    return (*result, count)


def refine_blocks(handle, *, parent=None, job=None, plus=None, selected=None):
    """Only called on a private copy of the best pre-refinement candidate."""
    import dense31 as d
    from capture_dense31 import Gemma4TextConfig
    from .quant_report import _Weights
    from .quant_guard import POLICIES

    start = time.monotonic()
    config = Gemma4TextConfig(**d.json.loads((d.cfg/"config.json").read_bytes())["text_config"])
    config._attn_implementation = "eager"
    data = d.load_file(d.work/"calibration_ids.safetensors", device="cpu")
    records = list(job.state.get("blocks", [])) if job else []
    restored = len(records)
    schedule = job.state.get("block_schedule") if job else None
    balanced = selected is not None
    if balanced and (plus or not selected or sorted(set(selected)) != selected
                     or selected[0] < 0 or selected[-1] >= config.num_hidden_layers):
        raise ValueError("Invalid selective block schedule")
    stop = selected[-1]+1 if balanced else config.num_hidden_layers
    legacy = bool(schedule["legacy"] if schedule else restored)
    steps = BALANCED_STEPS if balanced else (LEGACY_STEPS if legacy else STEPS)
    ids, pos, seg, indices = windows(data["train"], data["validation"], data["positions"],
                                     data["segments"], legacy=legacy, balanced=balanced)
    count = len(indices) - VALID
    policy = dict(legacy=legacy, steps=steps, accumulation=TRAIN, indices=indices)
    if balanced:
        if legacy or restored > stop:
            raise ValueError("Incompatible selective block checkpoint")
        policy["selected"] = selected
    public = None
    total = steps*TRAIN*ids.shape[1]
    mixed = bool(job and job.state.get("joint_recipe"))
    high = None
    if job and job.state.get("block_recipe"):
        from .quant_block_guard import accepts, index_scales, rules, validate_layer
        from .quant_high import RECIPE, PAGES, HighCohorts
        from .quant_high_output import OutputKL, needs_check
        if parent is None or parent is handle:
            raise ValueError("Guarded joint optimization requires a separate sealed parent")
        policy.update(guard=rules())
        if (not (mixed or plus) or job.state["block_recipe"] != RECIPE
                or legacy or (restored and not schedule)):
            raise ValueError("Incompatible mixed-context block recipe")
        high = job.high_plan
        mode = "high_plus" if plus else "balanced" if balanced else "high"
        if job.state.get("block_data") != high.signature or high.signature["mode"] != mode:
            raise ValueError("Missing or changed GSQ training plan")
    cohort_data = plus
    if mixed:
        from .quant_calibration import LARGE
        if legacy or plus or (restored and not schedule):
            raise ValueError("Incompatible joint calibration checkpoint.")
        if high:
            ids, pos, seg = high.validation
            indices = []
            count, steps, total = high.budget.windows, high.budget.steps, high.budget.tokens
            policy.update(cohort_windows=PAGES, mixed_context=high.signature)
        else:
            ids, pos, seg, count = mixed_windows(job, balanced, ids, pos, seg)
            indices = indices[-VALID:]
            steps, total = math.ceil(count / TRAIN), count * ids.shape[1]
        policy.update(steps=steps, indices=indices, calibration=job.state["joint_calibration"])
        if not high and job.state["joint_recipe"] == LARGE:
            from .quant_plus import Calibration, SinglePass, COHORT
            tokens, positions, segments = job.joint_data
            cohort_data = Calibration(SinglePass(count), tokens, policy["calibration"],
                                      job, positions, segments)
            ids, pos, seg = (v[-VALID:].clone() for v in (ids, pos, seg))
            policy["cohort_windows"] = COHORT
    if plus:
        from .quant_plus import LENGTH, WIDTH
        if legacy or ids.shape[1] != LENGTH or TRAIN != WIDTH or plus.job is not job:
            raise ValueError("Incompatible GSQ+ configuration")
        if high:
            ids, pos, seg = high.validation
            indices = []
            policy.update(cohort_windows=PAGES, mixed_context=high.signature)
        else:
            ids, pos, seg = ids[-VALID:], pos[-VALID:], seg[-VALID:]
            indices = indices[-VALID:]
        steps, count, total = plus.budget.steps, plus.budget.windows, plus.budget.tokens
        policy.update(steps=steps, indices=indices, gsq_plus=plus.metadata)
    if schedule is not None and schedule != policy:
        raise ValueError("GSQ calibration schedule differs from the saved stream")
    batching = f"{steps} steps × {TRAIN} windows"
    if mixed:
        batching = f"{steps} steps · {count} windows · {job.state['joint_recipe']}"
    limit = "maximum" if high else "processed"
    print(f"GSQ · {batching} · {min(total, count*ids.shape[1]):,} unique · "
          f"{total:,} {limit} tokens/block", flush=True)
    reader = _Weights(handle, torch.device("cpu"), writable=True)
    if high:
        public = HighCohorts(high, job, reader)
    elif cohort_data:
        from .quant_plus import Cohorts
        public = Cohorts(cohort_data, reader)
    if restored:
        from safetensors.torch import load_file
        from .disk_guard import payload
        path = payload(job, job.path(f"stream{restored%2}.bin"))
        with path.open("rb") as f:
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        if checksum != job.state["stream_hash"]:
            raise ValueError("Invalid residual-stream checkpoint")
        saved = load_file(str(path), device="cpu")
        embeds = [saved[k] for k in ("teacher", "student")]
        if any(x.shape != (*ids.shape, config.hidden_size) or x.dtype != d.bf for x in embeds):
            raise ValueError("Incompatible GSQ residual-stream dimensions")
        del saved
        print(f"GSQ · resume joint {restored}/{stop}", flush=True)
    else:
        head = d.pre + "embed_tokens.weight"
        embeds = [torch.empty((*ids.shape, config.hidden_size), dtype=d.bf) for _ in range(2)]
        for group in (ids // 1024).unique().tolist():
            offset = group*1024
            chosen = (ids >= offset) & (ids < offset+1024)
            pair = reader.pair(head, 60, rows=(offset, min(1024, config.vocab_size-offset)), measure=False)
            for dest, matrix in zip(embeds, pair, strict=True):
                dest[chosen] = matrix[ids[chosen]-offset]
        for dest in embeds:
            dest.mul_(torch.tensor(config.hidden_size**.5, dtype=d.bf))
        del dest, matrix, pair
    stream = Streams(*embeds, pos, seg, 0 if public else count, public, single_pass=mixed and not public,
                     guarded=bool(high or (job and job.state.get("quality_policy"))),
                     compare_full=bool(high or (job and job.state.get("acceptance_policy") in POLICIES)))
    del embeds
    checks = []
    retry = None
    if high:
        checks = list(job.state.get("block_output_checks", []))
        if restored < stop:
            public.output = OutputKL.build(public, config)
        if not checks and not restored:
            print(f"GSQ · 07 · {policy['guard']['output_every']}-layer KL + Top-1 checks · "
                  f"code cap {policy['guard']['code_limit_pct']}% · "
                  f"tail cap {policy['guard']['tail_limit_pct']}%", flush=True)
            checks.append(public.output.validate(stream, 0))
            job.save(block_output_checks=list(checks), block_schedule=policy)
        check_depths = {n for n in range(stop+1) if needs_check(n, config.num_hidden_layers)}
        check_depths.add(stop)
        if balanced:
            check_depths.update(layer+1 for layer in selected[1::2])
        expected = sorted(n for n in check_depths if n <= restored)
        if [c["depth"] for c in checks] != expected:
            raise ValueError("Incomplete High full output validation history")
        if any(not accepts(a, b, changed=r["accepted"])
               for a,b,r in zip(checks[:-1],checks[1:],records,strict=True)):
            raise ValueError("Stage 07 checkpoint contains a rejected layer")
        retry = job.state.get("joint_retry")
        if retry and (restored >= stop or retry["end"] != restored+1 or
                      retry["start"] != checks[-1]["depth"] or retry["end"] not in check_depths):
            raise ValueError("Incompatible stage 07 rollback checkpoint")
    safe = any(a["oom"] for info in records for a in info["attempts"])
    for i in range(restored, stop):
        state = d.layerweights(i, "cpu")
        keys = d.paths(i)
        packed = {name: Packed.from_tensor(reader.tensors[reader.names[keys[local]]],
                                           state[local].shape, d.gguf.GGML_QUANT_SIZES)
                  for name, local in NAMES.items() if local in state}
        incoming = stream.student if high else None
        if high or (restored and i == restored):
            # The code budget always refers to the sealed pre-07 GGUF, even
            # after an interrupted write to the private working copy.
            for name, value in packed.items():
                t = reader.tensors[reader.names[keys[NAMES[name]]]]
                parent.seek(t.data_offset)
                if parent.readinto(memoryview(value.data).cast("B")) != value.data.nbytes:
                    raise EOFError("Incomplete joint parent")
        if retry or (balanced and i not in selected):
            attempts = []
            stream.teacher, stream.student = run_bounded(
                partial(propagate, config, i, state, packed, stream),
                sizing(config, i, packed, stream), torch.device(d.dev), attempts, safe=safe)
            candidate = None
            if retry:
                # The previous residual slot still ends immediately before
                # this layer. Only its BF16 branch survives the retry.
                info = retry["last"]
                print(f"GSQ · resume layer validation {i+1}/{stop}", flush=True)
            else:
                info = dict(layer=i, forward_only=True, steps=0, accepted=False, attempts=attempts,
                            processed_train_tokens=0, backward_passes=0)
                print(f"GSQ · Balance · forward {i+1}/{stop}", flush=True)
        else:
            candidate, info = run_layer(config, i, state, packed, stream, torch.device(d.dev),
                                        safe=safe, steps=steps)
        safe |= any(attempt["oom"] for attempt in info["attempts"])
        if candidate:
            for name, value in candidate.items():
                packed[name].data[:] = value.data
        records.append(info)
        del candidate, state, packed
        if high and i+1 in check_depths:
            checks.append(validate_layer(job, parent, reader, stream, records, checks[-1], incoming, retry))
            retry = None
        del incoming
        if job:
            import os
            reader.reader.data.flush()
            os.fsync(handle.fileno())
            # Write the inactive slot directly. A full HQ pair exceeds 10 GiB.
            path = job.path(f"stream{len(records)%2}.bin")
            from .disk_guard import save_tensors
            checksum = save_tensors(job, path, {"teacher":stream.teacher.contiguous(),
                                                 "student":stream.student.contiguous()})
            pending = job.state.get("plus_progress")
            extra = dict(block_output_checks=list(checks), joint_retry=None) if high else {}
            job.save(f"joint {len(records)}/{stop}", blocks=list(records), **extra,
                     stream_hash=checksum, block_schedule=policy,
                     plus_progress=None)
            if pending:
                from .quant_plus_state import release
                release(job, pending)
    reader.reader.data.flush()
    peaks = {name: max(a.get(name, 0) for row in records for a in row["attempts"])
             for name in ("allocated_peak_bytes", "reserved_peak_bytes", "device_peak_bytes")}
    report = dict(peaks=peaks, optimizer="Lion", betas=[.9, .95], lr=.003, gradient_accumulation=TRAIN,
                target="output NMSE + 0.25 * post-attention NMSE",
                parameter="GGML code logits and block scale gain", error_propagation="accepted packed GGUF",
                gumbel=dict(resample="per microbatch", backward="replay same draw",
                            temperature=[1.1, .22], code_lr=.1, incumbent_logit=.45,
                            prior="relative source error in local code spacing",
                            legacy_scale_layers=[r["layer"] for r in records if "code_search" not in r
                                                 and "layer" in r and not r.get("forward_only")]),
                windows=indices, validation_windows=VALID, tokens_per_window=ids.shape[1],
                train_windows=count, steps=steps, window_schedule="cyclic",
                unique_train_tokens=min(total, count*ids.shape[1]),
                processed_train_tokens=total,
                layers=records, seconds=round(time.monotonic()-start, 3))
    if balanced:
        report.update(selected_layers=selected, selection="relative assigned risk + relative positive drift",
                      forward_only_layers=[r["layer"] for r in records if r.get("forward_only")],
                      processed_train_tokens_total=total*len(selected))
    if mixed:
        report.update(joint_calibration=job.state["joint_calibration"], window_schedule="single pass",
                      validation_indices=indices, windows=None, last_accumulation=count % TRAIN or TRAIN,
                      processed_train_tokens_total=total * (len(selected) if balanced else stop))
    if high:
        tokens = [r["processed_train_tokens"] for r in records]
        report.update(mixed_context=dict(high.signature, output_every=policy["guard"]["output_every"]),
                      scale_manifest=index_scales(job, reader, records),
                      guard=policy["guard"], window_schedule="mixed single pass with early stop",
                      validation_windows=len(public.layout), full_output_checks=checks,
                      target="output NMSE + 0.25 * post-attention NMSE + periodic full output KL",
                      kl_direction="BF16 || GGUF", max_steps=steps, steps_by_layer=[r["steps"] for r in records],
                      max_train_tokens=total, train_tokens_by_layer=tokens,
                      processed_train_tokens_total=sum(tokens),
                      train_tokens_per_layer_mean=sum(tokens)/(len(selected) if balanced else stop),
                      gradient_accumulation="1–4 sequences weighted by token count")
        for field in ("steps","processed_train_tokens","unique_train_tokens","validation_indices","last_accumulation"):
            report.pop(field, None)
    if plus and high:
        report["gsq_plus"] = plus.metadata
    elif plus:
        schedule = ("single pass" if not plus.budget.legacy and not plus.budget.repeat else
                    "full passes before reuse" if not plus.budget.legacy else
                    "proportional cohort replay" if plus.metadata.get("recipe") else "FineWeb-Edu cohort replay")
        report.update(gsq_plus=plus.metadata, window_schedule=schedule,
                      validation_indices=indices, windows=None)
    return report
