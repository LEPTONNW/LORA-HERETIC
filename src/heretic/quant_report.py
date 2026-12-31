# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure saved GGUF weights against their own BF16 checkpoint, one block at a time."""
from __future__ import annotations

import ctypes as C
import hashlib
import math
import re
from contextlib import nullcontext
from datetime import datetime, timezone

import numpy as np
import torch

from .quant_policy import aligned


def _error(sums):
    power, restored, residual, count = sums
    return {
        "rmse": math.sqrt(residual / max(count, 1)),
        "relative_l2": math.sqrt(residual / power) if power else None,
        "cosine": (power + restored - residual) / (2 * math.sqrt(power * restored))
                  if power and restored else None,
    }


class _Weights:
    safe = False

    def __init__(self, path, device, *, writable=False):
        import dense31 as d
        from native31 import library

        self.device, self.native = device, library()
        self.store = getattr(d, "reference_store", d.store)
        self.reader = d.gguf.GGUFReader(path, mode="r+" if writable else "r")
        self.tensors = {t.name: t for t in self.reader.tensors}
        converter = d.Gemma4Model(d.cfg, d.gguf.LlamaFileType.MOSTLY_BF16,
                                  d.work / 'layout.gguf',
                                  hparams=d.json.loads((d.cfg / 'config.json').read_bytes()))
        converter.prepare_tensors()
        self.names = {key: converter.map_tensor_name(converter._source_tensor_names[key])
                      for key in self.store.entries if key.startswith(d.pre)}
        self.groups = {i: [] for i in range(61)}
        self.sums = np.zeros((61, 4), dtype=np.float64)
        for t in self.tensors.values():
            i = int(t.name.split('.')[1]) if t.name.startswith('blk.') else 60
            fmt = t.tensor_type.name
            bits = re.match(r'I?Q(\d+)', fmt)
            self.groups[i].append(dict(name=t.name, format=fmt, elements=int(t.n_elements),
                                       bytes=int(t.n_bytes), nominal_bits=int(bits[1]) if bits else
                                       4 if fmt == "NVFP4" else 32,
                                       bpw=8 * int(t.n_bytes) / int(t.n_elements)))

    def pair(self, key, layer, *, rows=None, measure=True, student_only=False, packed=None):
        """Read contiguous complete GGML rows, including per-tensor NVFP4 scales."""
        import dense31 as d

        entry = self.store.entries[key]
        name = self.names[key]
        tensor = self.tensors[name]
        kind = tensor.tensor_type
        payload = tensor.data if packed is None else packed
        if packed is not None and (packed.nbytes != tensor.n_bytes or
                                   packed.dtype != np.uint8 or not packed.flags.c_contiguous):
            raise ValueError("Invalid packed validation matrix")
        block, size = d.gguf.GGML_QUANT_SIZES[kind]
        n = math.prod(entry.shape)
        if (n != tensor.n_elements or n % block or n // block * size != tensor.n_bytes
                or entry.dtype != 'BF16'):
            raise ValueError(f"Weight layout mismatch: {name}")
        start, count, shape = 0, n, entry.shape
        if rows is not None:
            start, count = rows[0] * shape[1], rows[1] * shape[1]
            shape = (rows[1], shape[1])
        unit = 1.0
        if kind.name == 'NVFP4':
            unit = float(self.tensors[name.removesuffix('.weight') + '.scale'].data.reshape(-1)[0])
        if kind.name != 'F32':
            suffix = kind.name.lower().removesuffix('_k') + ('_K' if kind.name.endswith('_K') else '')
            decode = getattr(self.native, 'dequantize_row_' + suffix)
            decode.argtypes = (C.c_void_p, C.c_void_p, C.c_int64)
            decode.restype = None
        if student_only and measure:
            raise ValueError("Measuring weights requires the source tensor")
        cmp = torch.empty(count, device=self.device, dtype=torch.bfloat16)
        ref = None
        if not student_only and not self.safe and rows is None and len(shape) == 2 and layer < 60:
            from .quant_bf16 import cached_matrix

            def map_source(_):
                data = np.memmap(entry.file, offset=entry.offset, mode="c",
                                 dtype=np.uint16, shape=shape)
                return torch.from_numpy(data).view(torch.bfloat16)

            # Use the restored tensor as ref itself; do not allocate a second
            # matrix or cache the (possibly modified) student GGUF payload.
            ref = cached_matrix(self.store, key, self.device, mapped=map_source)
            if ref is not None:
                ref = ref.view(-1)
        stream = not student_only and ref is None
        if stream:
            ref = torch.empty_like(cmp)
        with (entry.reader() if stream else nullcontext()) as f:
            if f is not None:
                f.seek(entry.offset + start*2)
            for i in range(0, count, 2**22):
                length = min(2**22, count-i)
                if f is not None:
                    buf = bytearray(f.read(length*2))
                    if len(buf) != length*2:
                        raise EOFError(key)
                    ref[i:i+length].copy_(torch.frombuffer(buf, dtype=torch.bfloat16).to(self.device))
                data = int(payload.ctypes.data) + (start+i)//block*size
                values = np.empty(length, dtype=np.float32)
                if kind.name == 'F32':
                    C.memmove(values.ctypes.data, data, length*4)
                else:
                    decode(data, values.ctypes.data, length)
                y = torch.from_numpy(values).to(self.device)
                if unit != 1:
                    y.mul_(unit)
                cmp[i:i+length].copy_(y)
                if measure:
                    xf = ref[i:i+length].float()
                    self.acc += torch.stack((xf.square().sum(), y.square().sum(),
                                             (xf-y).square().sum())).double()
        if measure:
            self.sums[layer, 3] += count
        return (None if student_only else ref.view(shape)), cmp.view(shape)

    def begin(self):
        self.acc = torch.zeros(3, device=self.device, dtype=torch.float64)

    def end(self, i):
        self.sums[i, :3] += self.acc.cpu().numpy()

    def report(self, i):
        tensors = self.groups[i]
        elements = sum(t["elements"] for t in tensors if not t['name'].endswith('.scale'))
        size = sum(t["bytes"] for t in tensors)
        return dict(layer=i if i < 60 else 'shared', elements=elements,
                    payload_bytes=size, effective_bpw=size*8/elements,
                    weight_error=_error(self.sums[i]), tensors=tensors)


def _distributions(weights, states, head, cap):
    # Merge softmax normalizers and E_ref[logit_ref - logit_gguf] in vocabulary
    # chunks so that the tied 262k-way head never needs two full copies in VRAM.
    vocab = weights.store.entries[head].shape[0]
    log_sums = [None, None]
    maxima = [None, None]
    winners = [None, None]
    mean = None
    best_two = None
    for start in range(0, vocab, 4096):
        rows = (start, min(4096, vocab-start))
        pair = weights.pair(head, 60, rows=rows)
        logits = []
        for j, matrix in enumerate(pair):
            z = torch.nn.functional.linear(states[j], matrix)
            if cap:
                z = torch.tanh(z / cap) * cap
            z = z.float()
            if j == 0:
                highs = z.topk(2,dim=-1).values
                best_two = highs if best_two is None else torch.cat((best_two,highs),-1).topk(2,dim=-1).values
            peak, idx = z.max(dim=-1)
            if start:
                winners[j] = torch.where(peak > maxima[j], idx+start, winners[j])
                maxima[j] = torch.maximum(peak, maxima[j])
            else:
                maxima[j], winners[j] = peak, idx
            logits.append(z)
        a, b = logits
        za = a.logsumexp(-1).double()
        zb = b.logsumexp(-1).double()
        d = (a.softmax(-1) * (a-b)).sum(-1, dtype=torch.float64)
        if start:
            merged = torch.logaddexp(log_sums[0], za)
            mean = mean * (log_sums[0]-merged).exp() + d * (za-merged).exp()
            log_sums = [merged, torch.logaddexp(log_sums[1], zb)]
        else:
            mean, log_sums = d, [za, zb]
    kl = mean + log_sums[1] - log_sums[0]
    if not torch.isfinite(kl).all() or kl.min().item() < -1e-4:
        raise ValueError("Invalid KL divergence on saved GGUF")
    kl = kl.clamp_min(0)
    return kl, winners[0] == winners[1], best_two[:,0]-best_two[:,1], vocab


def _metrics(distributions, mask):
    kl, matches, gap, vocab = distributions
    kl, matches = kl[mask], matches[mask]
    confident = gap[mask] >= .5
    return dict(kl_divergence=float(kl.mean()), kl_p95=float(torch.quantile(kl,.95)),
                kl_max=float(kl.max()), kl_direction="source || gguf", unit="nats",
                top1_agreement_pct=float(matches.double().mean()*100),
                top1_matches=int(matches.sum()), positions=kl.numel(), vocabulary=vocab,
                margin_threshold=.5, confident_positions=int(confident.sum()),
                confident_top1_pct=float(matches[confident].double().mean()*100) if confident.any() else None)


def report_line(quality):
    """The public summary always uses the held-out split of the measured bytes."""
    metrics = quality["metrics"]
    layers = quality["layers"]
    nmse = math.fsum(layer["hidden_state_nmse"] for layer in layers) / len(layers)
    return (f"report KL {metrics['kl_divergence']:.7f} nats · P95 {metrics['kl_p95']:.6f} · "
            f"Top-1 {metrics['top1_agreement_pct']:.3f}% "
            f"({metrics['top1_matches']:,}/{metrics['positions']:,}) · mean layer NMSE {nmse:.6g}")


def _sets():
    from quality_data31 import SELECTION, REPORT
    if not aligned():
        return SELECTION, REPORT
    from .quant_examples import SELECTION_EXTRA, REPORT_EXTRA
    return SELECTION + SELECTION_EXTRA, REPORT + REPORT_EXTRA


def _chunks(answers):
    """Stop a causal forward at the last scored logit in each batch."""
    for start in range(0, len(answers), 4):
        batch = slice(start, start + 4)
        stop = answers.shape[1]
        if aligned():
            stop = int(answers[batch].any(0).nonzero()[-1, 0]) + 1
        yield batch, stop


def _examples():
    from tokenizers import Tokenizer
    from quality_data31 import conversation
    import dense31 as d

    selection, report = _sets()
    tokenizer = Tokenizer.from_file(str(d.cfg/'tokenizer.json'))
    rows, tags, first, scored = [], [], [], []
    fingerprints = {}
    seen = set()
    for split, examples in (("selection", selection), ("report", report)):
        digest = hashlib.sha256()
        for tag, prompt, answer in examples:
            if prompt in seen:
                raise ValueError("Duplicate evaluation prompt")
            seen.add(prompt)
            ids, indices = conversation(tokenizer,prompt,answer)
            digest.update(d.json.dumps([ids, indices.start, indices.stop, tag]).encode())
            rows.append((torch.tensor(ids,dtype=torch.long),indices))
            tags.extend([tag]*len(indices))
            first.extend([True]+[False]*(len(indices)-1))
            scored.extend([split=="report"]*len(indices))
            if len(indices)==0:
                raise ValueError("No answer positions")
        fingerprints[split] = digest.hexdigest()
    ids = torch.nn.utils.rnn.pad_sequence([x for x,_ in rows],batch_first=True,padding_value=0)
    answers = torch.zeros_like(ids,dtype=torch.bool)
    for i,(_,span) in enumerate(rows):
        answers[i,span.start:span.stop] = True
    return ids, answers, torch.tensor(scored), torch.tensor(first), tags, fingerprints


@torch.inference_mode()
def quality_report(path, *, label="GGUF", reference=None):
    from .quant_resume import report_point
    quality = _quality_report(path, label=label, reference=reference)
    report_point(label, quality)
    return quality


def _quality_report(path, *, label, reference):
    from .quant_resume import active
    if active is not None and "benchmark_recipe" in active.state:
        from .quant_bench import score
        return score(path, label, active)
    import dense31 as d
    selection_set, report_set = _sets()
    dataset = "quant_examples.aligned-v1" if aligned() else "quality_data31"
    from capture_dense31 import (Gemma4RMSNorm, Gemma4TextConfig, Gemma4TextDecoderLayer,
                                 Gemma4TextRotaryEmbedding, KVSharingDict)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    w = _Weights(path, device)
    ids, answers, report, first, tags, hashes = _examples()
    chunks = list(_chunks(answers))
    ids, answers, report, first = (x.to(device) for x in (ids, answers, report, first))
    config = Gemma4TextConfig(**d.json.loads((d.cfg/'config.json').read_bytes())['text_config'])
    config._attn_implementation = 'eager'
    head = d.pre + 'embed_tokens.weight'
    width = config.hidden_size
    x = [torch.empty((*ids.shape,width),dtype=d.bf,device=device) for _ in range(2)]
    for group in (ids // 4096).unique().tolist():
        offset = group*4096
        selected = (ids >= offset) & (ids < offset+4096)
        rows = (offset,min(4096,w.store.entries[head].shape[0]-offset))
        pair = w.pair(head,60,rows=rows,measure=False)
        for j in range(2):
            x[j][selected] = pair[j][ids[selected]-offset]
    del pair
    mult = torch.tensor(width**.5, device=device, dtype=d.bf)
    x = [v*mult for v in x]
    length = ids.shape[1]
    if length > config.sliding_window or config.num_kv_shared_layers:
        raise ValueError("Unsupported evaluation context or shared KV layers")
    # Right padding can never affect an earlier prediction under causal attention.
    pos = torch.arange(length, device=device).unsqueeze(0)
    mask = torch.full((1,1,length,length),torch.finfo(d.bf).min,dtype=d.bf,device=device).triu(1)
    rope = Gemma4TextRotaryEmbedding(config,device=device)
    angles = {t:rope(x[0],pos,t) for t in set(config.layer_types)}
    # A job-local CPU cache avoids repeating the BF16 forward pass. Keep only
    # answer positions, never the full context, optimizer state or GPU tensors.
    reference_key = (d.store.signature, hashes["selection"], hashes["report"], str(device))
    needed = int(answers.sum()) * width * x[0].element_size() * 61
    if needed > 2*1024**3:
        reference = None
    cached = reference is not None and reference.get("key") == reference_key
    if reference is not None and not cached:
        reference.clear()
        reference["hidden"] = []
    drift = []
    for i in range(60):
        w.begin()
        states = [{}, {}]
        for local,key in d.paths(i).items():
            states[0][local], states[1][local] = w.pair(key,i)
        w.end(i)
        for j in range(int(cached), 2):
            with torch.device('meta'):
                block = Gemma4TextDecoderLayer(config,i)
            block.load_state_dict(states[j],strict=True,assign=True)
            block.eval()
            for batch, stop in chunks:
                chunk = x[j][batch, :stop]
                rotary = angles[config.layer_types[i]]
                if stop < length:
                    rotary = tuple(a[:, :stop] for a in rotary)
                chunk.copy_(block(chunk.contiguous(), position_embeddings=rotary,
                                  attention_mask=mask[..., :stop, :stop], position_ids=pos[:, :stop],
                                  shared_kv_states=KVSharingDict(None)))
            del block
        del states
        actual = reference["hidden"][i].to(device) if cached else x[0][answers]
        if reference is not None and not cached:
            reference["hidden"].append(actual.cpu())
        actual, decoded = actual.float(), x[1][answers].float()
        error = (actual-decoded).square().mean(-1)/actual.square().mean(-1).clamp_min(1e-20)
        if not torch.isfinite(error).all():
            raise ValueError(f"Invalid residual stream at layer {i}")
        drift.append(dict(selection=float(error[~report].mean()),report=float(error[report].mean())))
        print(f"{label} KL · layer {i+1}/60 · dev NMSE {drift[-1]['selection']:.5g}",flush=True)
    w.begin()
    norm = Gemma4RMSNorm(width,eps=config.rms_norm_eps).to(device,d.bf)
    for j,v in enumerate(w.pair(d.pre+"norm.weight",60)):
        if cached and j == 0:
            x[0] = reference["norm"].to(device)
        else:
            norm.weight.copy_(v)
            x[j] = norm(x[j][answers])
    if reference is not None and not cached:
        reference["norm"] = x[0].cpu()
        reference["key"] = reference_key
    values = _distributions(w,x,head,config.final_logit_softcapping)
    w.end(60)
    metrics = _metrics(values,report)
    selection = _metrics(values,~report)
    def by_group(examples, subset):
        return {t: _metrics(values, subset & torch.tensor([g == t for g in tags], device=device))
                for t in sorted({row[0] for row in examples})}

    splits = by_group(report_set, report)
    dev_groups = dict(by_group=by_group(selection_set, ~report)) if aligned() else {}
    layers = [dict(w.report(i),hidden_state_nmse=drift[i]["report"],
                   selection_hidden_state_nmse=drift[i]["selection"]) for i in range(60)]
    print(f"{label} · report KL {metrics['kl_divergence']:.7f} · answer top-1 "
          f"{metrics['top1_agreement_pct']:.2f}% ({metrics['top1_matches']}/{metrics['positions']})",flush=True)
    return dict(schema=2,measured_utc=datetime.now(timezone.utc).isoformat(),
                source_files=sorted({e.file.name for e in w.store.entries.values()}),
                source_dtype="BF16",evaluation="Gemma4 BF16 source vs GGML-dequantized BF16, teacher-forced answer positions",
                input_set=dataset+".REPORT",token_ids_sha256=hashes["report"],
                sequences=len(report_set),sequence_length=length,device=str(device),
                metrics=metrics,by_group=splits,first_token=_metrics(values,report & first),
                selection=dict(input_set=dataset+".SELECTION",sequences=len(selection_set),
                               token_ids_sha256=hashes["selection"],metrics=selection, **dev_groups),
                weight_error=_error(w.sums.sum(0)),layers=layers,shared=w.report(60))
