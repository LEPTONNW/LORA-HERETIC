# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small Windows x64 binding for the local b12977 C ABI. No server or child process."""

from __future__ import annotations

import ctypes as C
import hashlib
import os
import time
from contextlib import contextmanager
from functools import lru_cache

import numpy as np

# The web decoder imports this module without PyTorch. Keep training-only
# dependencies local so its CPU backend owns the process's only OpenMP runtime.
from . import trial_gguf

P = C.c_void_p
I = C.c_int32
U = C.c_uint32
F = C.c_float
B = C.c_bool
IP = C.POINTER(I)


def _fields(kind, names):
    return [(name, kind) for name in names.split()]


# Order and alignment must match include/llama.h in the pinned Windows release.
class _ModelParams(C.Structure):
    _fields_ = [
        *_fields(P, "devices tensor_buft_overrides"),
        *_fields(I, "n_gpu_layers split_mode load_mode lazy_mode main_gpu"),
        *_fields(P, "tensor_split progress_callback progress_callback_user_data kv_overrides"),
        *_fields(B, "vocab_only check_tensors use_extra_bufts no_host no_alloc load_mtp"),
    ]


class _ContextParams(C.Structure):
    _fields_ = [
        *_fields(U, "n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max n_outputs_max_per_seq"),
        *_fields(I, "n_threads n_threads_batch ctx_type rope_scaling_type pooling_type attention_type flash_attn_type"),
        *_fields(F, "rope_freq_base rope_freq_scale yarn_ext_factor yarn_attn_factor yarn_beta_fast yarn_beta_slow"),
        ("yarn_orig_ctx", U),
        *_fields(P, "cb_eval cb_eval_user_data"),
        *_fields(I, "type_k type_v"),
        ("moe_cache_size", C.c_size_t),
        ("moe_cache_cpu_share", F),
        *_fields(P, "abort_callback abort_callback_data"),
        *_fields(B, "embeddings offload_kqv no_perf op_offload swa_full kv_unified"),
        ("samplers", P), ("n_samplers", C.c_size_t), ("ctx_other", P),
    ]


class _Batch(C.Structure):
    _fields_ = [
        ("n_tokens", I), ("token", IP), ("embd", C.POINTER(F)), ("pos", IP),
        ("n_seq_id", IP), ("seq_id", C.POINTER(IP)), ("logits", C.POINTER(C.c_int8)),
    ]


def _bind(dll, symbol, result, *args):
    fn = getattr(dll, symbol)
    fn.argtypes = list(args)
    fn.restype = result
    return fn


@lru_cache(maxsize=1)
def libraries(*, require_cuda=False, nvfp4_kv=False, chat_fp4=False, tied_nvfp4=False,
              chat_bf16=False):
    if not require_cuda and os.environ.get("HERETIC_AUTO_CUDA") == "1":
        from .trial_runtime import configure, trial_status

        # All quantized trial formats use Q8 for the evaluation KV cache.
        configure("Q8", trial_status)
    cuda = trial_gguf.CUDA
    runtime = trial_gguf.RUNTIME
    from .trial_runtime import IQ_PREFILL_DLL, NVFP4_DLL, NVFP4_LEGACY_DLL
    custom = os.environ.get("HERETIC_CHAT_PLUGIN")
    explicit_inputs = custom in (NVFP4_DLL, NVFP4_LEGACY_DLL)
    if chat_bf16 and (not require_cuda or chat_fp4 or not explicit_inputs):
        raise RuntimeError("W4A16에는 전용 NVFP4 CUDA 모듈이 필요합니다.")
    if explicit_inputs:
        if not require_cuda or (chat_fp4 and custom != NVFP4_DLL):
            raise RuntimeError("선택한 GPU와 NVFP4 연산 입력이 호환되지 않습니다.")
        # This environment belongs to the dedicated decoder child. The plugin
        # intercepts NVFP4 before MMQ/MMVQ, including routed single-token decode.
        bits = 16 if chat_bf16 else 4 if chat_fp4 else 8
        os.environ["HERETIC_NVFP4_MODE"] = f"W4A{bits}"
        os.environ["GGML_CUDA_DISABLE_FUSION"] = "1"
    # b12977 reads this on first use. Keep activation precision consistent
    # across prefill, single-token decode and different evaluation batches.
    os.environ["GGML_CUDA_MMQ_PREC"] = "q4" if require_cuda and chat_fp4 else "q8"
    if require_cuda:
        os.environ.pop("GGML_CUDA_DISABLE_GRAPHS", None)
        os.environ["GGML_CUDA_GRAPH_OPT"] = "1"
        os.environ["GGML_CUDA_GRAPH_DEBUG"] = "1"
    path = cuda / "llama.dll"
    expected = "cb05b45b711db2a108badc576c64f27252e4ad8d570c5f83487c6728f3a18a8d"
    if tied_nvfp4:
        path = trial_gguf.PROJECT / "trial-chat" / "native" / "bin" / "llama-tied.dll"
        expected = path.with_suffix(".sha256").read_text(encoding="ascii").strip().lower()
    if os.name != "nt" or C.sizeof(P) != 8 or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError("Expected the installed Windows x64 llama.cpp b12977 CUDA DLL.")
    with os.add_dll_directory(str(cuda)), os.add_dll_directory(str(runtime)):
        base = C.CDLL(str(cuda / "ggml-base.dll"))
        backend = C.CDLL(str(cuda / "ggml.dll"))
        lib = C.CDLL(str(path))
        if nvfp4_kv or custom:
            # Register exactly one CUDA backend. Keep the base ABI and existing
            # optimized CPU implementation used by the standard b12977 build.
            name = custom or "ggml-cuda-kv.dll"
            if name not in {"ggml-cuda-kv.dll", "ggml-cuda-kv-legacy.dll", IQ_PREFILL_DLL,
                            NVFP4_DLL, NVFP4_LEGACY_DLL}:
                raise RuntimeError("알 수 없는 CUDA 모듈")
            plugin = trial_gguf.PROJECT / "trial-chat" / "native" / "bin" / name
            if not plugin.is_file():
                raise RuntimeError("NVFP4 KV용 CUDA 엔진이 없습니다. trial-chat/native/build-kv.cmd를 확인하세요.")
            with os.add_dll_directory(str(runtime) if custom else r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"):
                lib.cuda_backend = C.CDLL(str(plugin))
                if explicit_inputs:
                    actual = _bind(lib.cuda_backend, "heretic_nvfp4_mode", I)()
                    if actual != bits:
                        raise RuntimeError(f"NVFP4 CUDA 연산 입력 불일치 · W4A{bits} 요청, A{actual} 확인")
                    print(f"[chat] NVFP4 CUDA W4A{actual} · {name}", flush=True)
                if name == IQ_PREFILL_DLL:
                    threshold = _bind(lib.cuda_backend, "heretic_iq_prefill_min_tokens", I)()
                    if not chat_fp4 or threshold != 128:
                        raise RuntimeError("IQ FP4 프리필 모듈 설정 오류")
                    print(f"[chat] IQ FP4 prefill >= {threshold} tokens, Q8 decode", flush=True)
                def cpu_score(dll):
                    return _bind(dll, "ggml_backend_score", I)()

                lib.cpu_backend = max((C.CDLL(str(p)) for p in sorted(cuda.glob("ggml-cpu-*.dll"))),
                                      key=cpu_score)
                if not cpu_score(lib.cpu_backend):
                    raise RuntimeError("호환되는 b12977 CPU 백엔드가 없습니다.")
                register = _bind(backend, "ggml_backend_register", None, P)
                for device in (lib.cuda_backend, lib.cpu_backend):
                    registry = _bind(device, "ggml_backend_init", P)()
                    if not registry:
                        raise RuntimeError("NVFP4 KV 장치 등록 실패")
                    register(registry)
        elif require_cuda or os.environ.get("HERETIC_AUTO_CUDA") == "1":
            # This process has no Torch runtime to preload cuBLAS. Load the
            # pinned CUDA backend with the explicit Windows DLL search paths.
            lib.cuda_backend = C.CDLL(str(cuda / "ggml-cuda.dll"))
        if not (nvfp4_kv or custom):
            _bind(backend, "ggml_backend_load_all_from_path", None, C.c_char_p)(str(cuda).encode())
        _bind(lib, "llama_backend_init", None)()
        if not _bind(lib, "llama_supports_gpu_offload", B)():
            raise RuntimeError("The b12977 CUDA backend is unavailable.")
        if require_cuda:
            count = _bind(backend, "ggml_backend_dev_count", C.c_size_t)()
            get = _bind(backend, "ggml_backend_dev_get", P, C.c_size_t)
            name = _bind(base, "ggml_backend_dev_name", C.c_char_p, P)
            devices = [name(get(i)) for i in range(count)]
            if b"CUDA0" not in devices:
                raise RuntimeError("선택한 GPU가 llama.cpp 장치 목록에 없습니다. CUDA 런타임을 확인하세요.")
            system = _bind(lib, "llama_print_system_info", C.c_char_p)().decode("utf-8", "replace")
            mode = os.environ["HERETIC_NVFP4_MODE"] if explicit_inputs else os.environ["GGML_CUDA_MMQ_PREC"]
            print(f"[chat] GPU input={mode} GRAPH_OPT=1 {system}", flush=True)
            if chat_fp4 and "BLACKWELL_NATIVE_FP4 = 1" not in system:
                raise RuntimeError("Blackwell FP4 연산을 지원하는 CUDA 모듈을 확인하세요.")

    _bind(lib, "llama_model_default_params", _ModelParams)
    _bind(lib, "llama_context_default_params", _ContextParams)
    _bind(lib, "llama_model_load_from_file_ptr", P, P, _ModelParams)
    _bind(lib, "llama_model_free", None, P)
    _bind(lib, "llama_model_get_vocab", P, P)
    _bind(lib, "llama_vocab_n_tokens", I, P)
    _bind(lib, "llama_init_from_model", P, P, _ContextParams)
    _bind(lib, "llama_free", None, P)
    _bind(lib, "llama_adapter_lora_init_from_file_ptr", P, P, P)
    _bind(lib, "llama_adapter_lora_free", None, P)
    _bind(lib, "llama_set_adapters_lora", I, P, C.POINTER(P), C.c_size_t, C.POINTER(F))
    _bind(lib, "llama_batch_init", _Batch, I, I, I)
    _bind(lib, "llama_batch_free", None, _Batch)
    _bind(lib, "llama_get_memory", P, P)
    _bind(lib, "llama_memory_clear", None, P, B)
    _bind(lib, "llama_decode", I, P, _Batch)
    _bind(lib, "llama_get_logits_ith", C.POINTER(F), P, I)
    return lib, base


@contextmanager
def allocation_log(lib):
    """Keep the b12977 logger intact while classifying failed native calls."""
    callback = C.CFUNCTYPE(None, I, C.c_char_p, P)
    previous, data = P(), P()
    _bind(lib, "llama_log_get", None, C.POINTER(P), C.POINTER(P))(C.byref(previous), C.byref(data))
    set_log = _bind(lib, "llama_log_set", None, P, P)
    forward = callback(previous.value) if previous.value else None
    lib.memory_error = None
    graph_events = set()

    @callback
    def capture(level, text, unused):
        if not text:
            return
        message = text.lower()
        if b"cuda graph" in message:
            # Confirm the first capture and first reuse without logging every token.
            for key in (b"warmup complete", b"reused", b"warmup reset", b"update failed"):
                if key in message:
                    if key in graph_events:
                        return
                    graph_events.add(key)
                    break
        if message.startswith(b"adding stream at node "):
            return
        if any(marker in message for marker in (
            b"out of memory", b"out_of_memory", b"failed to allocate", b"cannot allocate memory",
            b"not enough memory", b"cudamalloc failed", b"allocation failed",
        )):
            lib.memory_error = text.decode("utf8", "replace").strip()
        if forward is not None:
            forward(level, text, data)
        else:
            os.write(2, text)

    try:
        set_log(C.cast(capture, P), None)
        yield
    finally:
        set_log(previous, data)


def failure(lib, message, fallback=RuntimeError):
    if lib.memory_error:
        raise MemoryError(f"{message} {lib.memory_error}")
    raise fallback(message)


@contextmanager
def file_pointer(file):
    """llama borrows a UCRT FILE*. Duplicate the open descriptor, never reopen a path."""
    crt = C.CDLL("ucrtbase.dll", use_errno=True)
    fdopen = _bind(crt, "_fdopen", P, I, C.c_char_p)
    fclose = _bind(crt, "fclose", I, P)
    file.flush()
    file.seek(0)
    fd = os.dup(file.fileno())
    try:
        # The previous native reader advanced the shared Windows file offset
        # outside Python's buffered stream. Always rewind the handle itself.
        os.lseek(fd, 0, os.SEEK_SET)
        pointer = fdopen(fd, b"rb")
        if not pointer:
            raise OSError(C.get_errno(), "_fdopen failed for temporary GGUF")
    except BaseException:
        os.close(fd)
        raise
    try:
        yield pointer
    finally:
        fclose(pointer)


@contextmanager
def loaded_model(lib, file, gpu_layers, *, progress=None):
    params = lib.llama_model_default_params()
    params.n_gpu_layers = gpu_layers
    params.load_mode = 0  # LLAMA_LOAD_MODE_NONE. Copy weights, no persistent file mapping.
    if progress is not None:
        # Keep the C callback alive until the blocking load returns. Never let a
        # disconnected browser propagate a Python exception across the C ABI.
        @C.CFUNCTYPE(B, F, P)
        def notify(fraction, _):
            try:
                progress(fraction)
                return True
            except Exception:
                return False

        params.progress_callback = C.cast(notify, P)
        params.progress_callback_user_data = None
    lib.memory_error = None
    with file_pointer(file) as fp:
        handle = lib.llama_model_load_from_file_ptr(fp, params)
    if not handle:
        failure(lib, "Could not load the temporary quantized model with this GPU/CPU split.")
    try:
        yield handle
    finally:
        lib.llama_model_free(handle)


def _width(length, limit):
    # b12977 aligns each non-unified sequence to 256 cache positions.
    return ((length + limit + 255) // 256) * 256


@contextmanager
def _context(lib, model, adapter, slots, width, engine, *, allocation_error=None, kv_type=8):
    engine.check_kv(slots, width)
    params = lib.llama_context_default_params()
    params.n_ctx = slots * width
    params.n_seq_max = slots
    params.n_batch = 512
    params.n_ubatch = 256
    params.n_outputs_max = slots
    params.n_outputs_max_per_seq = 1
    params.flash_attn_type = 1
    params.type_k = params.type_v = kv_type  # Training defaults to GGML_TYPE_Q8_0.
    params.swa_full = False
    params.kv_unified = False
    lib.memory_error = None
    ctx = lib.llama_init_from_model(model, params)
    if not ctx:
        if allocation_error is None:
            from .layer_cache import CapacityLimit
            allocation_error = CapacityLimit
        failure(lib, f"Failed to allocate trial KV for {slots} sequences of {width} tokens.", allocation_error)
    try:
        if adapter and lib.llama_set_adapters_lora(ctx, (P * 1)(adapter), 1, (F * 1)(1.0)):
            failure(lib, "llama.cpp could not activate the trial adapter.")
        yield ctx
    finally:
        # Discard all cached KV and the graph before freeing its LoRA.
        lib.llama_free(ctx)


def _generate(lib, ctx, batch, inputs, limit, eos, vocab):
    from .layer_cache import CapacityLimit
    lib.llama_memory_clear(lib.llama_get_memory(ctx), True)
    sequences = [[] for _ in inputs]
    pending = []

    def submit():
        if not batch.n_tokens:
            return
        lib.memory_error = None
        rc = lib.llama_decode(ctx, batch)
        if rc == 1:
            failure(lib, "llama.cpp could not reserve a KV slot for this batch.", CapacityLimit)
        if rc:
            failure(lib, f"Quantized decode failed (llama_decode={rc}). No partial score was recorded.")
        for row, seq in pending:
            values = lib.llama_get_logits_ith(ctx, row)
            if not values:
                raise RuntimeError("Missing quantized generation logits.")
            logits = np.ctypeslib.as_array(values, shape=(vocab,))
            token = int(logits.argmax())
            if not np.isfinite(logits[token]):
                raise ValueError("Non-finite quantized generation logits")
            sequences[seq].append(token)
        pending.clear()
        batch.n_tokens = 0

    def push(seq, pos, token, output):
        row = batch.n_tokens
        batch.token[row] = token
        batch.pos[row] = pos
        batch.n_seq_id[row] = 1
        batch.seq_id[row][0] = seq
        batch.logits[row] = int(output)
        if output:
            pending.append((row, seq))
        batch.n_tokens += 1
        if batch.n_tokens == 512:
            submit()

    batch.n_tokens = 0
    for seq, tokens in enumerate(inputs):
        for pos, token in enumerate(tokens):
            push(seq, pos, token, pos == len(tokens) - 1)
    submit()
    for step in range(1, limit):
        for seq, out in enumerate(sequences):
            if out[-1] not in eos:
                push(seq, len(inputs[seq]) + step - 1, out[-1], True)
        if not batch.n_tokens:
            break
        submit()
    return sequences


def _validate_inputs(lib, model, inputs):
    vocab = lib.llama_vocab_n_tokens(lib.llama_model_get_vocab(model))
    if not inputs:
        raise ValueError("quantized generation requires at least one prompt.")
    for tokens in inputs:
        if not tokens or min(tokens) < 0 or max(tokens) >= vocab:
            raise ValueError("Invalid input IDs for the temporary quantized vocabulary.")
    return vocab


def choose_batch_size(lib, model, inputs, limit, eos, maximum, precision, engine):
    """Measure one real concurrent group per candidate, without splitting or retrying."""
    from .layer_cache import CapacityLimit
    from .utils import print
    vocab = _validate_inputs(lib, model, inputs)
    best, best_rate = 0, -1.0
    maximum = min(maximum, 256)
    batch = lib.llama_batch_init(512, 0, 1)
    try:
        size = 1
        while size <= maximum:
            sample = [inputs[i % len(inputs)] for i in range(size)]
            width = _width(max(map(len, sample)), limit)
            print(f"* Trying {precision} batch size {size} ({width} positions per sequence)...")
            try:
                with _context(lib, model, None, size, width, engine) as ctx:
                    _generate(lib, ctx, batch, sample, 1, eos, vocab)
                    start = time.perf_counter()
                    outputs = _generate(lib, ctx, batch, sample, limit, eos, vocab)
                    elapsed = time.perf_counter() - start
            except MemoryError as error:
                if size == 1 or (not isinstance(error, CapacityLimit) and not engine.cache.safe_mode):
                    raise
                print(f"* {precision} batch {size} exceeded capacity. {error}")
                break
            tokens = sum(map(len, outputs))
            rate = tokens / max(elapsed, 1e-6)
            print(f"* {precision} batch {size}: {tokens} generated tokens, {rate:.2f} tok/s including prefill")
            if rate > best_rate:
                best, best_rate = size, rate
            size *= 2
    finally:
        lib.llama_batch_free(batch)
    if not best:
        raise ValueError("No quantized batch size could be measured.")
    return best


def generate(lib, model, adapter, inputs, limit, eos, batch_size, precision, engine):
    """Bucket by length, preserving every prompt and its original result position."""
    from .layer_cache import CapacityLimit
    from .tui_bridge import send
    from .utils import print
    if not 1 <= batch_size <= 256:
        raise ValueError("Select a quantized batch size between 1 and 256 before generation.")
    vocab = _validate_inputs(lib, model, inputs)
    groups = {}
    outputs = [None] * len(inputs)
    for index, tokens in enumerate(inputs):
        width = _width(len(tokens), limit)
        groups.setdefault(width, []).append(index)
    batch = lib.llama_batch_init(512, 0, 1)
    started = last = time.monotonic()
    done = generated = 0
    try:
        for width, indices in groups.items():
            slots = min(len(indices), batch_size)
            start = 0
            while start < len(indices):
                try:
                    with _context(lib, model, adapter, slots, width, engine) as ctx:
                        while start < len(indices):
                            ids = indices[start:start + slots]
                            results = _generate(lib, ctx, batch, [inputs[i] for i in ids], limit, eos, vocab)
                            for index, out in zip(ids, results, strict=True):
                                outputs[index] = out
                                generated += len(out)
                            start += len(ids)
                            done += len(ids)
                            now = time.monotonic()
                            send("generation", done=done, total=len(inputs), slots=slots,
                                 rate=generated / max(now - started, 1e-6))
                            if now - last >= 30 or done == len(inputs):
                                rate = generated / max(now - started, 1e-6)
                                print(f"* {precision} {done}/{len(inputs)} prompts, {generated} tokens, {rate:.1f} tok/s including prefill")
                                last = now
                except MemoryError as error:
                    if slots == 1 or (not isinstance(error, CapacityLimit) and not engine.cache.safe_mode):
                        raise
                    slots = min(slots // 2, len(indices) - start)
                    print(f"* Retrying remaining {precision} prompts with {slots} sequence(s).")
    finally:
        lib.llama_batch_free(batch)
    if any(out is None for out in outputs):
        raise RuntimeError("Incomplete quantized generation")
    return outputs
