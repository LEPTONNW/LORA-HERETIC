# SPDX-License-Identifier: AGPL-3.0-or-later
"""Serve decoder blocks from immutable VRAM, RAM and local safetensors."""

import hashlib
import json
import math
import shutil
import struct
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from accelerate import init_empty_weights
from huggingface_hub.serialization._base import parse_size_to_int
from torch import nn
from transformers import AutoConfig, GenerationConfig

from .layer_cache import LayerWeightCache
from .utils import get_file_sha256, print

CHUNK = 16 * 1024**2
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}


@dataclass(frozen=True)
class Entry:
    file: Path
    offset: int
    length: int
    shape: tuple[int, ...]
    dtype: str

    def reader(self):
        return self.file.open("rb", buffering=0)

    def load(self, device, dtype, buf):
        # Fill RAM weights directly. Only GPU loads need the staging buffer.
        result = torch.empty(self.shape, device=device, dtype=DTYPES[self.dtype])
        view = result.reshape(-1).view(torch.uint8)
        host = memoryview(view.numpy()) if device.type == "cpu" else None
        with self.reader() as f:
            f.seek(self.offset)
            for start in range(0, self.length, CHUNK):
                length = min(CHUNK, self.length - start)
                into = host[start : start + length] if host is not None else memoryview(buf)[:length]
                while into:
                    read = f.readinto(into)
                    if not read:
                        raise EOFError(f"Short tensor read from {self.file}")
                    into = into[read:]
                if host is None:
                    # Blocking copy. The next read can safely reuse the same bytes.
                    view[start : start + length].copy_(
                        torch.frombuffer(buf, dtype=torch.uint8, count=length)
                    )
        return result.to(dtype)


@dataclass(frozen=True)
class AdapterFactors:
    """An immutable selection from the Trial bank, without a live PEFT model."""
    a: torch.Tensor
    b: torch.Tensor
    scale: float = 1.0


class Checkpoint:
    def __init__(self, root: Path):
        self.root = root.resolve(strict=True)
        index = self.root / "model.safetensors.index.json"
        single = self.root / "model.safetensors"
        if index.exists() and single.exists():
            raise ValueError("Both single and indexed checkpoints exist in the model directory.")
        mapping = json.loads(index.read_bytes())["weight_map"] if index.exists() else None
        files = sorted(set(mapping.values())) if mapping else [single.name]
        self.entries: dict[str, Entry] = {}
        config_bytes = (self.root / "config.json").read_bytes()
        self.qwen4 = json.loads(config_bytes).get("model_type") == "qwen4_moe"
        signature = hashlib.sha256(config_bytes)
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
                     "tiktoken.model", "tokenization_qwen4.py", "encoding_qwen4.py"):
            path = self.root / name
            if path.is_file():
                signature.update(name.encode())
                signature.update(get_file_sha256(path).encode())
        for filename in files:
            path = (self.root / filename).resolve(strict=True)
            if path.parent != self.root or path.suffix != ".safetensors":
                raise ValueError(f"Invalid local checkpoint shard: {filename}")
            stat = path.stat()
            signature.update(f"{filename}:{stat.st_size}:{stat.st_mtime_ns}".encode())
            with path.open("rb") as f:
                length = struct.unpack("<Q", f.read(8))[0]
                if not 0 < length <= min(100_000_000, stat.st_size - 8):
                    raise ValueError(f"Invalid safetensors header: {path}")
                data = f.read(length)
            signature.update(data)
            header = json.loads(data)
            header.pop("__metadata__", None)
            pos = 0
            for key, rec in sorted(header.items(), key=lambda x: x[1]["data_offsets"][0]):
                a, b = rec["data_offsets"]
                shape = tuple(rec["shape"])
                dtype = rec["dtype"]
                if key in self.entries or (mapping is not None and mapping.get(key) != filename):
                    raise ValueError(f"Duplicate or incorrectly indexed weight: {key}")
                if a != pos or b < a or any(d < 0 for d in shape):
                    raise ValueError(f"Invalid offsets or shape for {key}")
                if dtype in DTYPES and b - a != math.prod(shape) * DTYPES[dtype].itemsize:
                    raise ValueError(f"Invalid tensor size for {key}")
                self.entries[key] = Entry(path, 8 + length + a, b - a, shape, dtype)
                pos = b
            if 8 + length + pos != stat.st_size:
                raise ValueError(f"Truncated or inconsistent shard: {path}")
        if mapping is not None and mapping.keys() != self.entries.keys():
            raise ValueError("Missing tensors from the checkpoint index.")
        self.signature = signature.hexdigest()

    def export(self, directory, limit, projections, *, precision, text_entries, progress=None):
        """Merge a selected trial into its own base. Keep vision and other weights intact."""
        if precision == "BF16":
            if text_entries is not None:
                raise ValueError("Unexpected replacement weights for the original BF16 model.")
            entries = self.entries
        else:
            if text_entries is None:
                raise ValueError("A quantized export requires its restored text weights.")
            self.validate_text(text_entries)
            entries = self.entries | text_entries
        out = Path(directory).resolve()
        if out.is_relative_to(self.root) or out.exists() and any(out.iterdir()):
            raise ValueError("Choose a new or empty output folder for the merged model.")
        out.mkdir(exist_ok=True, parents=True)
        budget = parse_size_to_int(limit) if isinstance(limit, str) else limit
        count = sum(e.length for e in entries.values())
        if shutil.disk_usage(out).free < count:
            raise OSError(f"Not enough free space for {count:,} bytes of model weights.")
        shards = [[]]
        used = 0
        for name, entry in entries.items():
            if used and used + entry.length > budget:
                shards.append([])
                used = 0
            shards[-1].append(name)
            used += entry.length
        weight_map = {}
        written = 0
        for number, keys in enumerate(shards, 1):
            filename = f"model-{precision}-{number:05}-of-{len(shards):05}.safetensors"
            offset = 0
            header = {"__metadata__": {"format": "pt", "source_precision": precision}}
            for name in keys:
                e = entries[name]
                header[name] = dict(
                    dtype=e.dtype, shape=e.shape, data_offsets=[offset, offset + e.length]
                )
                weight_map[name] = filename
                offset += e.length
            data = json.dumps(header, separators=(",", ":")).encode()
            data += b" " * (-len(data) % 8)
            print(f"* Writing {filename} ({offset / 2**30:.2f} GiB)")
            with (out / filename).open("xb") as f:
                f.write(struct.pack("<Q", len(data)))
                f.write(data)
                for name in keys:
                    self._write_tensor(f, entries[name], projections.get(name), precision != "BF16")
                    written += entries[name].length
                    if progress:
                        progress(written, count)
                if f.tell() != 8 + len(data) + offset:
                    raise IOError(f"Unexpected shard length in {filename}")
        # The conventional index makes precision-tagged files discoverable
        # through from_pretrained(directory), including single-shard exports.
        with (out / "model.safetensors.index.json").open("x", encoding="utf8") as f:
            json.dump(dict(metadata={"total_size": count}, weight_map=weight_map), f, indent=2)
        files = ("config.json", "generation_config.json", "processor_config.json",
                 "preprocessor_config.json", "chat_template.jinja", "video_preprocessor_config.json")
        if self.qwen4:
            files += ("tokenization_qwen4.py", "encoding_qwen4.py", "processing_qwen4.py",
                      "qwen4_detector.py", "configuration.json")
        for name in files:
            if (self.root / name).is_file():
                shutil.copyfile(self.root / name, out / name)
        if self.qwen4:
            from .qwen4_nvfp4 import copy_compat
            copy_compat(self.root, out)

    def validate_text(self, entries):
        expected = {key for key in self.entries if key.startswith("model.language_model.")}
        if self.qwen4 and "lm_head.weight" in self.entries:
            expected.add("lm_head.weight")
        if not expected or expected != entries.keys():
            raise ValueError("Incomplete replacement text checkpoint.")
        for name, entry in entries.items():
            original = self.entries[name]
            if (entry.shape, entry.dtype, entry.length) != (original.shape, original.dtype, original.length):
                raise ValueError(f"Different text weight layout for {name}.")

    @staticmethod
    @torch.no_grad()
    def _write_tensor(output, entry, projection, trial_fp16):
        if projection is not None:
            if isinstance(projection, AdapterFactors):
                a, b, scale = projection.a, projection.b, projection.scale
            else:
                a = projection.lora_A["default"].weight.detach().cpu()
                b = projection.lora_B["default"].weight.detach().cpu()
                scale = projection.scaling["default"]
            if trial_fp16:
                # write_adapter feeds FP16 factors to the quantized evaluator.
                # Round exactly once, then accumulate the merge in FP32.
                a, b = a.half().float(), b.half().float()
            if not torch.count_nonzero(b).item():
                projection = None
        with entry.reader() as f:
            f.seek(entry.offset)
            if projection is None:
                remaining = entry.length
                while remaining:
                    data = f.read(min(remaining, CHUNK))
                    if not data:
                        raise EOFError(str(entry.file))
                    output.write(data)
                    remaining -= len(data)
                return
            # Routed expert matrices are packed as [expert, output, input].
            # Merge independent rank-one deltas in bounded groups, with one BF16 rounding.
            if len(entry.shape) == 3:
                count, rows, cols = entry.shape
                if (entry.dtype != "BF16" or trial_fp16 or a.shape != (count, 1, cols)
                        or b.shape != (count, rows, 1)):
                    raise ValueError("Invalid packed BF16 expert adapter")
                expert_size = rows * cols * torch.bfloat16.itemsize
                step = max(1, CHUNK // expert_size)
                for start in range(0, count, step):
                    n = min(count - start, step)
                    buf = bytearray(f.read(n * expert_size))
                    if len(buf) != n * expert_size:
                        raise EOFError(str(entry.file))
                    w = torch.frombuffer(buf, dtype=torch.bfloat16).view(n, rows, cols)
                    delta = b[start:start+n] * a[start:start+n]
                    w.add_(delta.mul_(scale))
                    if not torch.isfinite(w).all():
                        raise ValueError("Non-finite expert weight while merging the adapter.")
                    output.write(buf)
                return
            # Same update as PEFT Linear.merge(), bounded by a row block.
            rows, cols = entry.shape
            dtype = DTYPES[entry.dtype]
            row_size = cols * dtype.itemsize
            step = max(1, CHUNK // row_size)
            for start in range(0, rows, step):
                n = min(rows - start, step)
                buf = bytearray(f.read(n * row_size))
                if len(buf) != n * row_size:
                    raise EOFError(str(entry.file))
                w = torch.frombuffer(buf, dtype=dtype).view(n, cols)
                w.add_((b[start : start + n] @ a) * scale)
                if not torch.isfinite(w).all():
                    raise ValueError("Non-finite weight while merging the adapter.")
                output.write(buf)


class _Group:
    """Nested leases let calibration reuse the layer across microbatches."""

    def __init__(self, module, cache: LayerWeightCache):
        self.device = cache.device
        self.cache = cache
        self.weights = []
        self.adapters = []
        self.trial_factors = None
        self.saved_adapters = []
        self.depth = 0
        module.register_forward_pre_hook(self._before)
        module.register_forward_hook(self._after, always_call=True)

    def _before(self, module, args):
        self.acquire()

    def _after(self, module, args, output):
        self.release()

    def acquire(self):
        if self.depth:
            self.depth += 1
            return
        self.depth = 1
        try:
            for owner, attr, placeholder, entry in self.weights:
                tensor = self.cache.get(entry, placeholder.dtype)
                if isinstance(placeholder, nn.Parameter):
                    tensor = nn.Parameter(tensor, requires_grad=False)
                setattr(owner, attr, tensor)
            resident = self.trial_factors.get(self) if self.trial_factors is not None else None
            for i, adapter in enumerate(self.adapters):
                # The selected plan stays on CPU. Calibration saves its own
                # snapshots inside the lease, so no write-back is required.
                original = adapter.weight
                self.saved_adapters.append((adapter, original))
                adapter.weight = resident[i] if resident is not None else nn.Parameter(
                    original.detach().to(self.device), requires_grad=original.requires_grad
                )
        except BaseException:
            self.release()
            raise

    def release(self):
        if not self.depth:
            return
        self.depth -= 1
        if self.depth:
            return
        for owner, attr, placeholder, _ in self.weights:
            setattr(owner, attr, placeholder)
        for adapter, original in self.saved_adapters:
            adapter.weight = original
        self.saved_adapters.clear()

    @contextmanager
    def active(self):
        self.acquire()
        try:
            yield
        finally:
            self.release()


class LayerStream:
    """Text-only forward path for local BF16 Gemma 4 Dense and Qwen4 MoE."""

    def __init__(self, model_class, settings, *, defer_cache=False):
        if not torch.cuda.is_available():
            raise ValueError("layer-stream requires the selected CUDA GPU.")
        path = Path(settings.model)
        self.store = Checkpoint(path)
        cfg = AutoConfig.from_pretrained(path, local_files_only=True)
        text = cfg.get_text_config()
        self.qwen4 = cfg.model_type == "qwen4_moe" and text.model_type == "qwen4_moe_text"
        gemma = (text.model_type == "gemma4_text" and not text.enable_moe_block
                 and not text.hidden_size_per_layer_input and not text.num_kv_shared_layers)
        if (not (self.qwen4 or gemma) or getattr(cfg, "quantization_config", None)
                or getattr(text, "quantization_config", None)):
            raise ValueError("Expected unquantized Gemma 4 Dense or Qwen4 MoE.")
        self.device = torch.device("cuda:0")
        self.dtype = torch.bfloat16
        self.baseline_scores = {}
        self.trial_engine = None
        self._kl_prefix = None
        with (torch.device("meta") if self.qwen4 else init_empty_weights(include_buffers=False)):
            net = model_class.from_config(cfg, dtype=self.dtype, experts_implementation="eager")
        net.config.name_or_path = settings.model
        if (path / "generation_config.json").is_file():
            net.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
        net.eval().requires_grad_(False)
        self.net = net
        prefix = "model.language_model" if cfg.model_type in ("gemma4", "qwen4_moe") else "model"
        self.text = net.get_submodule(prefix)
        self.paged_lookups = []
        if self.qwen4:
            from .qwen4_stream import prepare_text

            self.paged_lookups = prepare_text(self.text, self.store.entries, prefix)
            print(f"* Qwen4 MoE BF16 · {len(self.text.layers)} layers · PLE on demand "
                  "· attention output + shared expert down projection")
        # Only one loading operation runs at a time, including nested leases.
        policy = settings.layer_weight_cache
        if self.qwen4 and policy.qwen4_vram_target_percent is not None:
            policy = policy.model_copy(update={"vram_target_percent": policy.qwen4_vram_target_percent})
        self.cache = LayerWeightCache(self.device, bytearray(CHUNK), policy, qwen4=self.qwen4)
        self.paged_experts = []
        if self.qwen4:
            from .qwen4_experts import ExpertPool, prepare_experts

            self.decode_batch = settings.batch_size
            self.decode_top_k = text.num_experts_per_tok
            # The Qwen4 reference Gated DeltaNet carries one FP32 matrix per
            # value head and linear-attention layer for each live sequence.
            self.recurrent_bytes = (text.layer_types.count("linear_attention")
                                    * text.linear_num_value_heads * text.linear_key_head_dim
                                    * text.linear_value_head_dim * 4)
            self.expert_pool = ExpertPool(self.cache)
            self.paged_experts = prepare_experts(self.text, self.store.entries, prefix, self.expert_pool)
        self.layers = [_Group(layer, self.cache) for layer in self.text.layers]
        self.embedding = _Group(self.text.embed_tokens, self.cache)
        self.head = _Group(net.lm_head, self.cache)
        self.finalizer = self.text.hyper_connection_mixer if self.qwen4 else self.text.norm
        self.norm = _Group(self.finalizer, self.cache)
        self.projections = {}
        self.names = {}
        self._passes = 0
        net.register_forward_pre_hook(self._before_pass)
        net.register_forward_hook(self._report)
        # Keep the device of generate() and its scratch tensors off meta even
        # between leases. This zero-sized marker never enters the output model.
        net.register_parameter("_stream_device", nn.Parameter(
            torch.empty(0, device=self.device, dtype=self.dtype), requires_grad=False
        ))
        entries = self.store.entries
        consumed = {key for lookup in self.paged_lookups for key in lookup.keys}
        consumed.update(key for experts in self.paged_experts for key in experts.keys)
        modules = list(self.text.named_modules())
        modules = [(prefix + ("." + k if k else ""), v) for k, v in modules]
        modules.append(("lm_head", net.lm_head))
        for name, mod in modules:
            relative = name.removeprefix(prefix + ".")
            if relative.startswith("layers."):
                group = self.layers[int(relative.split(".")[1])]
            elif relative == "embed_tokens":
                group = self.embedding
            elif relative == "lm_head":
                group = self.head
            elif relative == "norm" or (self.qwen4 and relative.split(".")[0] == "hyper_connection_mixer"):
                group = self.norm
            else:
                group = None
            for attr, tensor in [*mod.named_parameters(recurse=False), *mod.named_buffers(recurse=False)]:
                key = f"{name}.{attr}"
                if attr in mod._non_persistent_buffers_set:
                    if tensor.is_meta:
                        raise ValueError(f"Uninitialized rotary or runtime buffer: {key}")
                    setattr(mod, attr, tensor.to(self.device))
                    continue
                if key == "lm_head.weight" and key not in entries and text.tie_word_embeddings:
                    key = prefix + ".embed_tokens.weight"
                entry = entries.get(key)
                if group is None or entry is None or entry.shape != tuple(tensor.shape):
                    raise ValueError(f"Unsupported, missing or incompatible text weight: {key}")
                if entry.dtype not in DTYPES:
                    raise ValueError(f"Unsupported source dtype {entry.dtype}: {key}")
                if self.qwen4 and DTYPES[entry.dtype] != tensor.dtype:
                    raise ValueError(f"Expected {tensor.dtype} for Qwen4 tensor {key}, got {entry.dtype}")
                if key.endswith((".o_proj.weight", ".down_proj.weight")) and entry.dtype != "BF16":
                    raise ValueError(f"Expected BF16 ARA weights: {key}")
                if isinstance(tensor, nn.Parameter) and not tensor.is_meta:
                    raise ValueError(f"Unexpected resident parameter: {key}")
                group.weights.append((mod, attr, tensor, entry))
                consumed.add(key)
                if attr == "weight":
                    self.names[id(mod)] = key
        unused = [k for k in entries if k.startswith(prefix + ".") and k not in consumed]
        if unused:
            raise ValueError(f"Unmapped decoder weights: {unused[:3]}")
        largest = max(sum(e.length for *_, e in g.weights) for g in self.layers)
        if self.qwen4:
            # Decoding streams one routed row at a time. The full set of experts
            # is never required as additional permanent workspace.
            self.cache.block_reserve = max(largest, 256 * 2**20)
        print(f"* Layer streaming: {len(self.layers)} blocks, largest {largest / 2**20:.1f} MiB, "
              f"embedding {entries[prefix + '.embed_tokens.weight'].length / 2**30:.2f} GiB")
        self._last_report = time.monotonic()
        if not defer_cache:
            self.populate_cache()

    def populate_cache(self):
        """Keep the BF16 cache off the GPU until the quantized setup context is gone."""
        if not self.cache.uses:
            self.cache.populate([self.embedding, *self.layers, self.norm, self.head])
            if self.paged_experts:
                self.expert_pool.configure(self.paged_experts, self.paged_lookups,
                                           batch_size=self.decode_batch, top_k=self.decode_top_k)
            self._last_report = time.monotonic()

    def _before_pass(self, module, args):
        if self.paged_experts:
            pipeline = self.expert_pool.pipeline
            if pipeline is not None and not pipeline.begin():
                return
            prefill = pipeline is not None and pipeline.paired and not pipeline.decoding
            state_bytes = 2 * pipeline.rows * self.recurrent_bytes if prefill else 0
            self.expert_pool.begin_pass(self._passes, state_bytes=state_bytes)
        self.cache.check_host_pressure()
        self.cache.file_bytes = 0

    def _report(self, module, args, output):
        pipeline = self.expert_pool.pipeline if self.paged_experts else None
        completed = pipeline.end() if pipeline is not None else 1
        if not completed:
            return
        if pipeline is not None:
            self.expert_pool.prefill_floor = 0
        self._passes += completed
        now = time.monotonic()
        if self._passes == completed or now - self._last_report >= 60:
            extra = " · " + self.expert_pool.report() if self.paged_experts else ""
            print(f"* Decoder pass {self._passes} read "
                  f"{self.cache.file_bytes / 2**30:.3f} GiB from the weight files.{extra}")
            self._last_report = now

    def bind_adapters(self, model):
        # PEFT inherits the base layer's meta device. Allocate only A and B.
        for i, group in enumerate(self.layers):
            targets = model.get_layer_modules(i)
            if set(targets) != {"attn.o_proj", "mlp.down_proj"} or any(
                len(modules) != 1 for modules in targets.values()
            ):
                raise ValueError(f"Unexpected streamed projection set at layer {i}.")
            for modules in targets.values():
                for mod in modules:
                    key = self.names[id(mod.base_layer)]
                    if mod.fan_in_fan_out or key in self.projections:
                        raise ValueError(f"Unsupported projection: {key}")
                    self.projections[key] = mod
                    for adapter in (mod.lora_A["default"], mod.lora_B["default"]):
                        adapter.weight = nn.Parameter(
                            torch.zeros(adapter.weight.shape, dtype=torch.float32, device="cpu")
                        )
                        group.adapters.append(adapter)

    @contextmanager
    def text_weights(self, entries):
        """Resolve decoder, embedding and output head reads against the supplied snapshot."""
        groups = [self.embedding, *self.layers, self.norm, self.head]
        if self.trial_engine is not None or any(g.depth for g in groups):
            raise RuntimeError("Cannot switch the base during an active pass.")
        self.store.validate_text(entries)
        replacement = {self.store.entries[k]: v for k, v in entries.items()}
        old = [group.weights for group in groups]
        try:
            for lookup in (*self.paged_lookups, *self.paged_experts):
                lookup.bind(entries)
            for group, original in zip(groups, old, strict=True):
                group.weights = [(m, attr, p, replacement[e]) for m, attr, p, e in original]
            yield
        finally:
            for lookup in (*self.paged_lookups, *self.paged_experts):
                lookup.bind(self.store.entries)
            for group, original in zip(groups, old, strict=True):
                group.weights = original

    def save_merged(self, directory, max_shard_size, *, precision, text_entries):
        if not self.projections or any(g.depth for g in self.layers):
            raise RuntimeError("No selected adapter or an active decoder block.")
        self.store.export(
            directory, max_shard_size, self.projections,
            precision=precision, text_entries=text_entries,
        )
