# SPDX-License-Identifier: AGPL-3.0-or-later
"""Share one quantized Gemma 4 base between the setup and evaluation passes."""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from . import trial_llama
from .layer_cache import CapacityLimit, is_oom
from .system import empty_cache
from .trial_gguf import PROJECT, write_adapter, write_base
from .utils import print


@contextmanager
def _scratch(kind):
    if os.name != "nt" or not hasattr(os, "O_TEMPORARY"):
        raise RuntimeError("Quantized trials require Windows delete-on-close handles.")
    # On Windows NamedTemporaryFile(delete=True) opens with O_TEMPORARY from
    # creation. The OS deletes that file even when the process is terminated.
    # No path-based deletion, shared cleanup directory, or scan for older runs.
    temporary = NamedTemporaryFile(
        dir=PROJECT, prefix=f".heretic-{kind}-", suffix=".gguf", delete=True
    )
    path = Path(temporary.name)
    try:
        with temporary as file:
            yield file
    finally:
        if path.exists():
            raise OSError(f"Temporary {kind} handle closed but the file is still present: {path}")
        if kind != "trial-lora":
            print(f"* Temporary {kind} file removed.")


class _TrialEngine:
    def __init__(self, model, lib, file, packed, lifetime):
        self.model = model
        self.cache = model.layer_stream.cache
        self.file = file
        self.packed = packed
        self.lifetime = lifetime
        self.precision = model.settings.trial_format
        self.cache_scheme = {
            "NVFP4": "gemma4-nvfp4-w4a8-b12977-v1",
            "Q4_K_M": "gemma4-q4km-b12977-v2",
            "Q6_K": "gemma4-q6k-b12977-v1",
            "Q8_0": "gemma4-q80-b12977-v1",
        }[self.precision]
        self.lib = lib
        self.names = packed.projections
        self.baseline = True
        self.batch_limit = 256
        eos = model.layer_stream.net.generation_config.eos_token_id
        self.stop = set(eos if isinstance(eos, (list, tuple)) else [eos])

    def load(self):
        stream = self.model.layer_stream
        gpu_layers = _gpu_layers(stream, self.packed)
        self.cpu_layers = len(stream.layers) + 1 - gpu_layers
        self.handle = self.lifetime.enter_context(trial_llama.loaded_model(self.lib, self.file, gpu_layers))

    def reload_safe(self, stage):
        # Only called after the failed KV/context, LoRA and batch have unwound.
        # Reusing the open file preserves every weight and the current Trial.
        self.lifetime.close()
        self.cache.recover(stage)
        self.load()

    def _retry(self, action, stage):
        try:
            return action()
        except (MemoryError, RuntimeError, OSError) as error:
            if self.cache.safe_mode or not is_oom(error):
                raise
        self.reload_safe(stage)
        if self.model.settings.trial_batch_size:
            self.batch_limit = max(1, self.batch_size // 2)
        print(f"* {stage}  ·  안전 모드에서 같은 작업을 다시 시도합니다.")
        return action()

    @property
    def batch_size(self):
        return min(self.model.settings.trial_batch_size, self.batch_limit)

    def check_kv(self, slots, width):
        # b12977 places each layer's KV with its weights. Q8_0 stores
        # 32 values per 34 bytes, for both K and V.
        stream = self.model.layer_stream
        sizes = [
            2 * slots * (16 * 256 * min(width, 1024 + 256) if kind == "sliding_attention"
                         else 4 * 512 * width) // 32 * 34
            for kind in stream.text.config.layer_types
        ]
        gpu = sum(sizes[self.cpu_layers:])
        room = stream.cache.vram_room()
        if gpu > room:
            raise CapacityLimit(f"KV needs {gpu/2**30:.2f} GiB, {max(0, room)/2**30:.2f} GiB within target.")
        if self.cpu_layers:
            stream.cache.reserve_host(sum(sizes[:self.cpu_layers]), reserved=gpu)

    @contextmanager
    def _adapter(self):
        if self.baseline:
            # Also applies when additional trials follow a menu model selection.
            yield None
            return
        adapter = None
        try:
            with _scratch("trial-lora") as file:
                if write_adapter(self.model.layer_stream, self.names, file):
                    self.lib.memory_error = None
                    with trial_llama.file_pointer(file) as fp:
                        adapter = self.lib.llama_adapter_lora_init_from_file_ptr(self.handle, fp)
                    if not adapter:
                        trial_llama.failure(self.lib, "Could not load the selected trial LoRA.")
            yield adapter
        finally:
            if adapter:
                self.lib.llama_adapter_lora_free(adapter)

    def _encode(self, prompts):
        model = self.model
        # Keep the HF template, prefix, tokenizer, EOS IDs and decoding rules.
        # Strip only padding, including when an EOS token doubles as PAD.
        inputs = []
        for start in range(0, len(prompts), 32):
            enc = model.encode_prompts(prompts[start:start + 32])
            for ids, mask in zip(enc["input_ids"], enc["attention_mask"], strict=True):
                inputs.append(ids[mask.bool()].tolist())
        return inputs

    def choose_batch_size(self, prompts):
        settings = self.model.settings
        return self._retry(lambda: trial_llama.choose_batch_size(
            self.lib, self.handle, self._encode(prompts), settings.max_response_length,
            self.stop, settings.max_batch_size, self.precision, self,
        ), "양자화 배치 탐색")

    def responses(self, prompts, *, prefix=False):
        return self._retry(lambda: self._responses(prompts, prefix), "응답 접두사" if prefix else "거부율 평가")

    def _responses(self, prompts, prefix):
        if prefix and not self.baseline:
            raise RuntimeError("Prefix detection must use the unmodified trial base.")
        inputs = self._encode(prompts)
        empty_cache()
        stage = "response prefix" if prefix else ("refusal baseline" if self.baseline else "refusal trial")
        print(f"* {self.precision} {stage}: {len(inputs)} prompts, batch up to {self.batch_size}")
        with self._adapter() as adapter:
            outputs = trial_llama.generate(
                self.lib, self.handle, adapter, inputs,
                self.model.settings.max_response_length, self.stop, self.batch_size, self.precision, self,
            )
        # Prefix checks must see the same special tokens as get_responses_batched.
        return self.model.tokenizer.batch_decode(outputs, skip_special_tokens=not prefix)


@contextmanager
def temporary_base(model, study):
    """Rebuild only from this study's original shards and verify every packed tensor."""
    precision = model.settings.trial_format
    lib, gg = trial_llama.libraries()
    print(f"* Building temporary {precision} from the original BF16 shards.")
    cache = model.layer_stream.cache
    with _scratch("trial-" + precision.lower()) as file:
        base = None
        try:
            base = write_base(model.layer_stream, gg, file, precision)
        except (MemoryError, RuntimeError, OSError) as error:
            if cache.safe_mode or not is_oom(error):
                raise
        if base is None:
            # This handle belongs exclusively to this conversion attempt.
            file.seek(0)
            file.truncate(0)
            cache.recover("임시 GGUF 변환")
            base = write_base(model.layer_stream, gg, file, precision)
        expected = study.user_attrs.get("trial_base_sha256")
        if expected is None:
            study.set_user_attr("trial_base_sha256", base.digest)
        elif expected != base.digest:
            raise ValueError("저장된 탐색과 양자화 가중치가 다릅니다. 기존 점수와 혼합할 수 없습니다.")
        yield lib, file, base


def _gpu_layers(stream, base):
    # llama.cpp places the output head first, then decoder layers from the end.
    # Leave space for BF16 KL (including its tied head) or the evaluation KV.
    workspace = sum(entry.length for *_, entry in stream.head.weights)
    while stream.cache.gpu and stream.cache.vram_room() < sum(base.layer_bytes) + workspace:
        stream.cache.reduce_vram()
    budget = stream.cache.vram_room() - workspace
    count = 0
    for size in reversed(base.layer_bytes):
        if size > budget:
            break
        budget -= size
        count += 1
    if not count:
        raise CapacityLimit("Insufficient VRAM for the output head and BF16 KL workspace.")
    host = base.input_bytes + sum(base.layer_bytes[:-count])
    stream.cache.reserve_host(host, reserved=sum(base.layer_bytes[-count:]) + workspace)
    print(f"* {base.precision} GPU layers {count}/{len(base.layer_bytes)} including head, "
          f"CPU weights ~{host/2**30:.2f} GiB.")
    return count


@contextmanager
def trial_session(model, base, *, setup=False):
    """Load only for setup or evaluation. Reopen the same handle at offset zero."""
    stream = model.layer_stream
    if stream is None or stream.trial_engine is not None:
        raise RuntimeError("Expected an idle layerwise model.")
    if any(group.depth for group in stream.layers):
        raise RuntimeError("Cannot start evaluation during an active layer operation.")
    empty_cache()
    try:
        lib, file, packed = base
        if packed.precision != model.settings.trial_format:
            raise ValueError("Trial format differs from the loaded model.")
        if not setup and packed.projections.keys() != stream.projections.keys():
            raise ValueError("Tensor mapping differs from the selected BF16 LoRA projections.")
        stage = "setup" if setup else "refusal evaluation"
        print(f"* Loading temporary {packed.precision} for {stage} (KV Q8_0).")
        empty_cache()
        with trial_llama.allocation_log(lib), ExitStack() as lifetime:
            engine = _TrialEngine(model, lib, file, packed, lifetime)
            try:
                engine.load()
            except (MemoryError, RuntimeError, OSError) as error:
                if engine.cache.safe_mode or not is_oom(error):
                    raise
            else:
                stream.trial_engine = engine
            if stream.trial_engine is None:
                engine.reload_safe("양자화 모델 적재")
                stream.trial_engine = engine
            try:
                yield stream.trial_engine
            finally:
                stream.trial_engine = None
    finally:
        empty_cache()
