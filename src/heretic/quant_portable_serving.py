# SPDX-License-Identifier: AGPL-3.0-or-later
"""Serving metadata for native, standalone GGUF exports. No Torch in the decoder."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
from uuid import uuid4


def servable(meta):
    if meta.get("architecture") == "heretic" or meta.get("container") == "heretic":
        return False
    return meta.get("pipeline") != "portable-gsq-v1" or meta.get("container") == "gguf"


_EXTRA = ("added_tokens.json", "special_tokens_map.json", "merges.txt", "vocab.json",
          "tokenizer.model", "tokenizer.model.v3", "tokenizer.tiktoken", "tiktoken.model",
          "qwen.tiktoken", "sentencepiece.bpe.model", "spiece.model", "vocab.txt", "tekken.json")


def _fingerprint(folder):
    from .quantization import TOKEN_FILES
    h = hashlib.sha256(b"portable-chat-v1")
    for name in (*TOKEN_FILES, *_EXTRA):
        path = folder / name
        if path.is_file():
            if path.resolve() != path:
                raise ValueError("Linked tokenizer asset")
            h.update(name.encode())
            with path.open("rb") as fp:
                h.update(hashlib.file_digest(fp, "sha256").digest())
    return h.hexdigest()


def source_fingerprint(folder):
    return hashlib.sha256((_fingerprint(folder)+_fingerprint(folder/"tokenizer-compat")).encode()).hexdigest()


def _retain(folder):
    from .quantization import TOKEN_FILES, tokenizer_folder
    key = _fingerprint(folder)
    target = tokenizer_folder(key)
    if not target.exists():
        tmp = target.with_name(key + "." + uuid4().hex + ".partial")
        tmp.mkdir(parents=True)
        for name in (*TOKEN_FILES, *_EXTRA):
            source = folder / name
            if source.is_file() and source.resolve() == source:
                shutil.copyfile(source, tmp / name)
        if _fingerprint(tmp) != key:
            raise ValueError("Chat tokenizer changed during export")
        tmp.rename(target)
    elif _fingerprint(target) != key:
        raise ValueError("Retained chat tokenizer differs from source")
    return key


def metadata(expected, folder, config):
    """Use actual GGUF block IDs (which may include NextN/MTP) and tensor sizes."""
    from collections import Counter
    layers = Counter()
    head = lookup = 0
    for key, row in expected.items():
        size = int(row["bytes"])
        match = re.match(r"blk\.(\d+)\.", key)
        if match:
            layers[int(match[1])] += size
        elif key in ("token_embd.weight", "per_layer_token_embd.weight", "position_embd.weight"):
            lookup += size
            # A tied output head may require its own device copy.
            if key == "token_embd.weight" and "output.weight" not in expected:
                head += size
        else:
            head += size
    count = max(layers, default=-1) + 1
    if count > 65536:
        raise ValueError("Invalid GGUF layer index")
    result = dict(layer_bytes=[layers[i] for i in range(count)] + [head], lookup=lookup)
    folder = Path(folder)
    compat = folder / "tokenizer-compat"
    if (compat / "tokenizer.json").is_file():
        result["chat_tokenizer"] = _retain(compat)
    elif (not (folder / "tokenizer.json").exists() or
          any((folder / key).is_file() for key in _EXTRA)):
        result["chat_tokenizer"] = _retain(folder)
    return result


def cache_bytes(config, count, width, cache):
    """Estimate full/sliding KV and recurrent state separately for each decoder."""
    cfg = config.get("text_config") or config
    kinds = cfg.get("layer_types") or ()

    def per_layer(index, *keys, default):
        for key in keys:
            value = cfg.get(key)
            if isinstance(value, list):
                value = value[index] if index < len(value) else None
            if isinstance(value, int) and value > 0:
                return value
        return default

    result = []
    for i in range(count):
        heads = per_layer(i, "num_attention_heads", "n_head", default=1)
        kv = per_layer(i, "num_key_value_heads", "num_kv_heads", default=heads)
        hidden = per_layer(i, "hidden_size", "n_embd", default=4096)
        dim = per_layer(i, "head_dim", default=max(1, hidden // heads))
        keys = per_layer(i, "qk_head_dim", default=dim)
        values = per_layer(i, "v_head_dim", default=dim)
        kind = kinds[i] if i < len(kinds) else "full_attention"
        if kind in ("linear_attention", "mamba", "recurrent", "ssm"):
            k = per_layer(i, "linear_key_head_dim", default=dim)
            v = per_layer(i, "linear_value_head_dim", default=dim)
            v_heads = per_layer(i, "linear_num_value_heads", default=heads)
            k_heads = per_layer(i, "linear_num_key_heads", default=kv)
            window = per_layer(i, "linear_conv_kernel_dim", default=4)
            result.append(4 * (v_heads*k*v + window*(2*k*k_heads+v*v_heads)))
            continue
        span = width
        window = per_layer(i, "sliding_window", default=0)
        if kind == "sliding_attention" and window:
            span = min(width, window+256)
        size = (keys+values)*kv*span
        result.append((size+31)//32 * cache.bytes_per_32)
    return result + [0]


def generation(folder):
    folder = Path(folder)
    path = folder / "generation_config.json"
    gen = json.loads(path.read_bytes()) if path.exists() else {}
    if gen.get("eos_token_id") is None:
        cfg = json.loads((folder / "config.json").read_bytes())
        gen["eos_token_id"] = (cfg.get("text_config") or cfg).get("eos_token_id")
    eos = gen["eos_token_id"]
    gen["eos_token_id"] = [eos] if isinstance(eos, int) else list(eos or [])
    for key, default in (("temperature", 1.), ("top_p", 1.), ("top_k", 0)):
        if gen.get(key) is None:
            gen[key] = default
    return gen


class ChatTokenizer:
    """Render this model's own local chat template and only use verified delimiters."""

    def __init__(self, meta, folder):
        from .quantization import tokenizer_folder
        from transformers import AutoTokenizer
        if meta.get("chat_tokenizer"):
            folder = tokenizer_folder(meta["chat_tokenizer"])
            if _fingerprint(folder) != meta["chat_tokenizer"]:
                raise ValueError("Chat tokenizer fingerprint mismatch")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        except (KeyError, OSError, ValueError, TypeError):
            from transformers import PreTrainedTokenizerFast
            if not (folder / "tokenizer.json").is_file():
                raise
            # A compatible fast tokenizer may have an unknown HF class name.
            # The retained tokenizer.json already defines the actual token IDs.
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
                folder, local_files_only=True, trust_remote_code=False)
        self.encode = self.tokenizer.encode
        self.decode = self.tokenizer.decode
        vocab = self.tokenizer.get_vocab()
        self.markers = (None, None)
        self.prompt_marker = ""
        for begin, end, prefix in (("<think>", "</think>", "<think>\n"),
                                   ("<|channel>", "<channel|>", "<|channel>thought\n")):
            if begin in vocab and end in vocab:
                self.markers = (int(vocab[begin]), int(vocab[end]))
                self.prompt_marker = prefix
                break

    def encode_chat(self, messages, thinking):
        if self.tokenizer.chat_template:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        else:
            # A base model may only have a tokenizer, without a chat template.
            text = "\n".join(m["role"] + "\n" + m["content"] for m in messages) + "\nassistant\n"
        if thinking and self.prompt_marker and not text.rstrip().endswith(self.prompt_marker.rstrip()):
            text += self.prompt_marker
        return self.encode(text, add_special_tokens=False)
