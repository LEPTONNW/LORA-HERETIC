# SPDX-License-Identifier: AGPL-3.0-or-later
"""Qwen4-35B-A3B BF16 text path. The visual tower and MTP remain on disk."""

import hashlib
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from torch import nn

# Official Qwen/Qwen4-35B-A3B at c93e56b88723044caa5fb44d752795e41f7a0cc8.
# Load only these two audited files. Never enable remote code for arbitrary models.
TOKENIZER_CODE = {
    "encoding_qwen4": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tokenization_qwen4": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
}


def load_tokenizer(directory):
    from importlib.util import find_spec

    if not find_spec("tiktoken") or not find_spec("transformers.models.qwen4_moe"):
        raise RuntimeError("Qwen4 BF16 의존성을 확인하세요. requirements-qwen4-bf16.txt")
    root = Path(directory).resolve(strict=True)
    sources = {}
    for name, digest in TOKENIZER_CODE.items():
        path = root / (name + ".py")
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"Qwen4 공식 토크나이저와 파일 내용이 다릅니다. {path.name}")
        sources[name] = compile(source, str(path), "exec")
    # Avoid importing the optional structured-generation plugin at startup.
    package = "_heretic_qwen4_tokenizer"
    parent = ModuleType(package)
    parent.__path__ = []
    sys.modules[package] = parent
    for name, source in sources.items():
        module = ModuleType(f"{package}.{name}")
        module.__file__ = source.co_filename
        module.__package__ = package
        sys.modules[module.__name__] = module
        exec(source, module.__dict__)
    return module.Qwen4Tokenizer.from_pretrained(str(root), local_files_only=True)


def encode_chats(tokenizer, chats, prefix):
    # A text round-trip can turn literal user text into control tokens.
    rows = tokenizer.apply_chat_template(chats, add_generation_prompt=True, tokenize=True)
    extra = tokenizer.encode(prefix) if prefix else []
    return tokenizer.pad(
        [{"input_ids": ids + extra} for ids in rows],
        padding=True, return_attention_mask=True, return_tensors="pt",
    )


class PagedNGram(nn.Module):
    """Read the selected rows of the 128 original BF16 shards without concatenation."""

    def __init__(self, entries, keys, shape):
        super().__init__()
        self.keys = keys
        self.rows, self.width = shape
        self.tags = self.values = None
        self.bind(entries)

    @property
    def weight(self):
        # The upstream lookup consults weight.device before calling this module.
        return torch.empty(0, device="cpu", dtype=torch.bfloat16)

    def bind(self, entries):
        parts = [entries[key] for key in self.keys]
        if not parts or any(e.dtype != "BF16" or len(e.shape) != 2 or e.shape[0] <= 0
                            or e.shape[1] != self.width for e in parts):
            raise ValueError("Invalid Qwen4 PLE shard layout")
        self.offsets = np.cumsum([0, *(e.shape[0] for e in parts)], dtype=np.int64)
        if self.offsets[-1] != self.rows:
            raise ValueError("Incomplete Qwen4 PLE embedding")
        self.parts = parts
        self.maps = {}
        if self.tags is not None:
            self.tags.fill(-1)
        self.hits = self.requests = 0

    @property
    def cache_bytes(self):
        return 0 if self.tags is None else self.tags.nbytes + self.values.nbytes

    def reserve(self, budget):
        """Direct-mapped immutable BF16 rows. Collisions only change the hit rate."""
        self.tags = self.values = None
        count = min(self.rows, budget // (8 + 2 * self.width))
        if count:
            tags = np.full(count, -1, dtype=np.int64)
            values = np.empty((count, self.width), dtype=np.uint16)
            self.tags, self.values = tags, values

    def _read(self, unique):
        data = np.empty((len(unique), self.width), dtype=np.uint16)
        bounds = np.searchsorted(unique, self.offsets)
        for part in np.flatnonzero(np.diff(bounds)):
            if part not in self.maps:
                entry = self.parts[part]
                self.maps[part] = np.memmap(
                    entry.file, mode="r", dtype="<u2", offset=entry.offset, shape=entry.shape,
                )
            a, b = bounds[part:part + 2]
            data[a:b] = self.maps[part][unique[a:b] - self.offsets[part]]
        return data

    def forward(self, ids):
        idx = ids.detach().to(device="cpu", dtype=torch.long).reshape(-1).numpy()
        unique, inverse = np.unique(idx, return_inverse=True)
        if unique.size and (unique[0] < 0 or unique[-1] >= self.rows):
            raise IndexError("Qwen4 PLE row outside checkpoint")
        self.requests += len(unique)
        if self.tags is None:
            data = self._read(unique)
        else:
            slots = unique % len(self.tags)
            hit = self.tags[slots] == unique
            self.hits += int(hit.sum())
            if hit.all():
                data = self.values[slots]
            else:
                # Copy hits out before replacing any colliding slots. Never return
                # a view of the cache to a caller, even for a single token.
                data = np.empty((len(unique), self.width), dtype=np.uint16)
                data[hit] = self.values[slots[hit]]
                missing = unique[~hit]
                fetched = self._read(missing)
                data[~hit] = fetched
                dest, pick = np.unique(slots[~hit], return_index=True)
                self.tags[dest] = -1
                self.values[dest] = fetched[pick]
                self.tags[dest] = missing[pick]
        return torch.from_numpy(data[inverse]).view(torch.bfloat16).reshape(*ids.shape, self.width)


def prepare_text(text, entries, prefix):
    # All parameters start on meta, including the >38 GiB n-gram embedding.
    # Rebuild only the small non-persistent rotary buffers from config.
    text.rotary_emb = type(text.rotary_emb)(text.config)
    lookups = []
    for i, layer in enumerate(text.layers):
        if layer.ple is None:
            continue
        owner = layer.ple.ple_embedding
        base = f"{prefix}.layers.{i}.ple.ple_embedding.ngram_embedding"
        keys = [f"{base}.shard_{n}.weight" for n in range(text.config.split_ngram_parts)]
        if f"{base}.weight" in entries:
            keys = [f"{base}.weight"]
        lookup = PagedNGram(entries, keys, owner.ngram_embedding.weight.shape)
        owner.ngram_embedding = lookup
        lookups.append(lookup)
    return lookups


def forward_layer(text, layer, hidden, batch, mask, positions):
    """Mirror Qwen4MoeTextModel.forward with one active block and no decoding cache."""
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

    args = dict(config=text.config, inputs_embeds=hidden, attention_mask=mask, cache=None)
    conv_mask = create_recurrent_attention_mask(**args)
    # Transformers normalizes "full_attention" to "indexed_attention".
    indexed = create_compression_mask(**args) if layer.layer_type != "linear_attention" else None
    ids = None
    if layer.ple is not None:
        ids = batch["input_ids"].to(hidden.device)
        if conv_mask is not None:
            eos = text.config.eos_token_id
            ids = torch.where(conv_mask.bool(), ids, eos[0] if isinstance(eos, list) else eos)
    return layer(
        hidden, position_embeddings=text.rotary_emb(hidden, positions[None].expand(3, -1, -1)),
        attention_mask=indexed, conv_mask=conv_mask, cache=None, ple_input_ids=ids,
    )
