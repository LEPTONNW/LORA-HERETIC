# SPDX-License-Identifier: AGPL-3.0-or-later
"""Score BF16 and converted weights on disjoint fixed full-prompt suites."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import tempfile

import torch

from . import disk_guard, quant_bench_data as data, quant_resume
from .quant_bench import Layout
from .quant_report import _metrics

VERSION = data.VERSION + ".portable-v1"


class Renderer:
    """Use local tokenizer data only. Keep both tool schema and call in the prompt."""

    def __init__(self, folder):
        folder = Path(folder)
        compat = folder / "tokenizer-compat"
        source = compat if (compat / "tokenizer.json").is_file() else folder
        config = {}
        for root in (folder, source):
            if (root / "tokenizer_config.json").is_file():
                config.update(json.loads((root / "tokenizer_config.json").read_bytes()))
        if (source / "tokenizer.json").is_file():
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(str(source / "tokenizer.json"))
            self.tok.no_truncation()
            self.tok.no_padding()
            self.fast = True
        else:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
            self.fast = False
        template = config.get("chat_template")
        for path in (folder / "chat_template.jinja", source / "chat_template.jinja"):
            if path.is_file():
                template = path.read_text(encoding="utf8")
                break
        if isinstance(template, list):
            template = {t["name"]: t["template"] for t in template}
        self.templates = template if isinstance(template, dict) else {"default": template}
        self.special = {key: (value.get("content", "") if isinstance(value, dict) else value or "")
                        for key, value in config.items() if key.endswith("_token")}
        self.identity = [VERSION, hashlib.sha256(data._canonical([self.templates, self.special])).hexdigest()]
        self._warned = set()

    def encode(self, text):
        result = self.tok.encode(text, add_special_tokens=False)
        return result.ids if self.fast else result

    def _render(self, messages, tools):
        from transformers.utils.chat_template_utils import render_jinja_template
        from jinja2.exceptions import TemplateError

        template = (self.templates.get("tool_use") if tools else None) or self.templates.get("default")
        if template:
            try:
                text = render_jinja_template(
                    [messages], tools=tools, chat_template=template, add_generation_prompt=False,
                    enable_thinking=False, **self.special)[0][0]
                if not tools or text.count(tools[0]["function"]["name"]) >= 2:
                    return text
            except (TemplateError, ValueError, TypeError, KeyError, IndexError):
                # Some local templates require multimodal content or reject tool calls.
                pass
        mode = "tools" if tools else "chat"
        if mode not in self._warned:
            print(f"Bench · {mode} · local template unavailable or incomplete · explicit role/JSON framing",
                  flush=True)
            self._warned.add(mode)
        parts = ["Tools\n" + json.dumps(tools, ensure_ascii=False)] if tools else []
        for message in messages:
            body = message.get("content") or ""
            if message.get("tool_calls"):
                body += json.dumps(message["tool_calls"], ensure_ascii=False)
            parts.append(message["role"] + "\n" + body)
        return (self.special.get("bos_token", "") + "\n".join(parts)
                + (self.special.get("eos_token") or "\n"))

    def __call__(self, messages, tools=None):
        text = self._render(messages, tools)
        ids = self.encode(text)
        if tools:
            name = tools[0]["function"]["name"]
            start = text.rfind(name)
            if start <= text.find(name):
                raise ValueError("Missing tool schema or assistant call")
            end = max(text.rfind("}"), text.rfind("</function>"), text.rfind("</tool_call>"))
            if end <= start:
                end = len(text)
            # Convert character boundaries to the next-token prediction coordinates
            # used by Layout. Keep the assistant call distinct from the tool schema.
            a = max(1, len(self.encode(text[:start])) - 1)
            b = min(len(ids)-1, len(self.encode(text[:end+1])))
            self._call = ids, [a, b]
        return ids

    def call_span(self, ids):
        if self._call[0] is not ids:
            raise ValueError("Stale benchmark tool span")
        return self._call[1]


def _prepare(folder, tokenizer_hash, vocab, job):
    render = Renderer(folder)
    sets, hashes = data.prepare(folder, tokenizer_hash, rendering=(render, render.encode, render.tok),
                                vocab_limit=vocab)
    if hashes["SELECTION"] == hashes["REPORT"]:
        raise ValueError("Selection and report documents must be independent")
    if job is not None:
        if job.state.get("benchmark_hashes", hashes) != hashes:
            raise ValueError("Benchmark inputs changed since the checkpoint")
        if "benchmark_hashes" not in job.state:
            job.save(benchmark_hashes=hashes)
        job.benchmark = sets, hashes
    return sets, hashes


@contextmanager
def _weights(runtime, transform, lookup):
    previous = runtime.transform, runtime.lookup_transform
    runtime.transform, runtime.lookup_transform = transform, lookup
    try:
        yield
    finally:
        runtime.transform, runtime.lookup_transform = previous


def _inputs(layout, spans, device):
    lengths = [n for _, n in spans]
    ids = torch.nn.utils.rnn.pad_sequence(
        [layout.ids[start:start+n] for start, n in spans], batch_first=True)
    mask = torch.arange(ids.shape[1])[None, :] < torch.tensor(lengths)[:, None]
    return ids.to(device), mask.to(device)


class _Drift:
    """Keep a single batch's hidden states on host, spilling overflow to the job drive."""

    def __init__(self, stack, mask, job):
        from .quant_sampling import host_room
        self.stack = stack
        self.mask = mask
        self.job = job
        self.capacity = max(0, min(4 << 30, host_room(85) - (1 << 30)))
        self.records = []
        self.values = []
        self.spill = None

    def capture(self, output):
        value = output[0] if isinstance(output, (list, tuple)) else output
        if value.shape[:2] != self.mask.shape:
            raise ValueError("Block hidden states are not token-aligned")
        # Treat parallel residual streams as channels of the same predicted
        # token, not as several independent benchmark positions.
        return value[self.mask].flatten(start_dim=1)

    def teacher(self, index, output):
        value = self.capture(output).to("cpu", copy=True).contiguous()
        slot = value
        if value.nbytes > self.capacity:
            directory = self.job.folder if self.job else None
            disk_guard.check(directory)
            if self.spill is None:
                self.spill = self.stack.enter_context(tempfile.TemporaryFile(dir=directory))
            slot = self.spill.tell()
            self.spill.write(memoryview(value.view(torch.uint8).numpy()).cast("B"))
        else:
            self.capacity -= value.nbytes
        self.records.append((index, value.shape, value.dtype, slot))

    def candidate(self, index, output):
        value = self.capture(output)
        ref_index, shape, dtype, slot = self.records[len(self.values)]
        if ref_index != index or value.shape != shape:
            raise ValueError("Layer order or shape changed between benchmark passes")
        ref = slot
        if isinstance(slot, int):
            ref = torch.empty(shape, dtype=dtype)
            self.spill.seek(slot)
            if self.spill.readinto(memoryview(ref.view(torch.uint8).numpy()).cast("B")) != ref.nbytes:
                raise EOFError("Incomplete benchmark states")
        self.records[len(self.values)] = None
        result = torch.empty(len(value), device=value.device, dtype=torch.float32)
        for offset in range(0, len(value), 1024):
            sl = slice(offset, offset+1024)
            part = ref[sl].to(value.device, dtype=torch.float32)
            result[sl] = (value[sl].float() - part).square().sum(-1) / part.square().sum(-1).clamp_min(1e-20)
        self.values.append((index, result.cpu()))


def _forward(runtime, ids, mask, observe, transform, lookup):
    with ExitStack() as stack:
        stack.enter_context(_weights(runtime, transform, lookup))
        for index, block in enumerate(runtime.blocks):
            def hook(module, args, output, i=index):
                observe(i, output)
            stack.callback(block.register_forward_hook(hook).remove)
        hidden = runtime.forward(ids, attention_mask=None if len(ids) == 1 else mask.long())
        if not runtime.blocks:
            observe("final", hidden)
        return hidden[mask]


def _project(runtime, hidden, weight, transform, lookup):
    with _weights(runtime, transform, lookup):
        return runtime.project(hidden, weight=weight).float()


def _score(runtime, a, b, transform, lookup, vocab):
    with _weights(runtime, None, None):
        teacher = runtime.weight(runtime.head)
    with _weights(runtime, transform, lookup):
        candidate = runtime.weight(runtime.head)
    # Limit each dense probability tile to 16 MiB, independent of vocabulary.
    rows = max(1, min(1024, (4 << 20) // vocab))
    values = []
    for offset in range(0, len(a), rows):
        sl = slice(offset, offset + rows)
        x = _project(runtime, a[sl], teacher, None, None)
        y = _project(runtime, b[sl], candidate, transform, lookup)
        if x.shape != y.shape or x.shape[-1] != vocab:
            raise ValueError("Wrong projected vocabulary in portable benchmark")
        best = x.topk(2, dim=-1).values
        p, q = x.log_softmax(-1), y.log_softmax(-1)
        # Padded vocab entries may be deliberately masked in both projections.
        delta = (p-q).masked_fill(p.isneginf(), 0)
        kl = (p.exp() * delta).sum(-1, dtype=torch.float64)
        values.append((kl, x.argmax(-1) == y.argmax(-1), best[:, 0] - best[:, 1]))
    kl, hits, gap = [torch.cat(v).cpu() for v in zip(*values)]
    if not torch.isfinite(kl).all() or kl.min() < -1e-4:
        raise ValueError("Invalid full-vocabulary KL")
    return kl.clamp_min(0), hits, gap


@torch.inference_mode()
def evaluate(folder, tokenizer_hash, runtime, transform, lookup, job):
    """Evaluate identical unpadded positions, reporting only held-out data at top level."""
    if not runtime.head or transform is None:
        raise ValueError("An identified LM head and an encoded GGUF weight transform are required")
    vocab = runtime.store.entries[runtime.head].shape[0]
    if vocab < 2:
        raise ValueError("Invalid model vocabulary")
    sets, hashes = _prepare(folder, tokenizer_hash, vocab, job)
    layout = Layout(sets)
    scores = []
    drift = []
    layer_ids = None
    n = len(layout.ids)
    done = 0
    model = getattr(runtime, "model", None)
    # Do not right-pad when the original graph lacks a padding mask.
    masked = model is None or "attention_mask" in inspect.signature(model.forward).parameters
    for spans in layout.batches(2048 if masked else 1):
        disk_guard.check()
        ids, mask = _inputs(layout, spans, runtime.device)
        with ExitStack() as stack:
            trace = _Drift(stack, mask, job)
            a = _forward(runtime, ids, mask, trace.teacher, None, None)
            b = _forward(runtime, ids, mask, trace.candidate, transform, lookup)
            current = [i for i, _ in trace.values]
            if (not current or len(current) != len(trace.records)
                    or (layer_ids is not None and current != layer_ids)):
                raise ValueError("Inconsistent benchmark hidden-state traces")
            layer_ids = current
            drift.append(torch.stack([v for _, v in trace.values]))
        scores.append(_score(runtime, a, b, transform, lookup, vocab))
        done += len(a)
        quant_resume.progress(phase="Verify", done=done, total=n)
        if done == n or done // 16384 != (done-len(a)) // 16384:
            print(f"Bench · {done:,}/{n:,} · {vocab:,} logits", flush=True)
        del a, b
    if done != n:
        raise ValueError("Missing benchmark positions")
    values = (*[torch.cat(v) for v in zip(*scores)], vocab)
    nmse = torch.cat(drift, dim=1)
    return summarize_scores(runtime, sets, hashes, layout, layer_ids, values, nmse)


def summarize_scores(runtime, sets, hashes, layout, layer_ids, values, nmse):
    """Identical selection/report metrics for microbatch and layer-major scoring."""
    n = len(layout.ids)
    if not torch.isfinite(nmse).all() or nmse.shape[1] != n:
        raise ValueError("Invalid hidden-state drift")

    def summarize(split, included):
        def metrics(mask):
            return _metrics(values, mask & included)
        groups = {k: metrics(layout.tags == i) for i, k in enumerate(data.QUOTAS)}
        if not (included & layout.calls).any() or not (included & layout.late).any():
            raise ValueError("Benchmark must contain tool calls and long-context positions")
        return dict(input_set=f"{VERSION}.{split}", token_ids_sha256=hashes[split],
                    sequences=len(sets[split]), sequence_length=data.LIMIT, input_tokens=data.BUDGET,
                    metrics=metrics(included), by_group=groups, first_token=metrics(layout.first),
                    tool_call_body=metrics(layout.calls), long_context_8192_plus=metrics(layout.late))

    report = summarize("REPORT", layout.report)
    report.update(schema=2, measured_utc=datetime.now(timezone.utc).isoformat(),
                  source_files=sorted({e.file.name for e in runtime.store.entries.values()}),
                  source_dtype=runtime.store.entries[runtime.head].dtype, device=str(runtime.device),
                  evaluation="Local text graph vs GGUF-decoded weights, full prompt positions v1",
                  benchmark=dict(version=VERSION, tokens_per_split=data.BUDGET,
                      max_context=data.LIMIT, group_input_tokens=data.QUOTAS,
                      scored="All next tokens excluding each document's first input and padding",
                      framing="Local chat template, explicit role and JSON framing if incomplete",
                      sources={k:dict(dataset=r, revision=v, path=p, sha256=h)
                               for k,(r,v,p,h) in data.SOURCES.items()},
                      gov_report_prefix_bytes=data.GOV_BYTES),
                  selection=summarize("SELECTION", ~layout.report),
                  layers=[dict(layer=i, hidden_state_nmse=float(row[layout.report].double().mean()),
                               selection_hidden_state_nmse=float(row[~layout.report].double().mean()))
                          for i, row in zip(layer_ids, nmse, strict=True)])
    return report
