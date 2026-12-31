# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local chat on the original BF16 model, trials and saved GGUF files."""
from __future__ import annotations

import codecs
import ctypes as C
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import tomllib
import traceback
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

from .project_paths import MODEL, PROJECT_ID, ROOT, STAGED, checkpoint_model, staged_journal
from .study_lock import marker_busy
from .tui_status import Hardware, Snapshot
from .nvfp4_modes import ACTIVATIONS, MODES
from .original_chat import original_model, check_original
from .trial_chat_context import (
    ANSWER, BUDGET, CACHES, CONTEXT, CONTEXTS, kv_sizes, options, prepare_chat,
)

GIB = 2**30
FORMATS = {"NVFP4", "Q4_K_M", "Q6_K", "Q8_0"}
IQ_PROFILES = {"IQ2_S", "IQ2_M", "IQ3_S"}


def thought_loop(tokens):
    """Return the period of a sustained token loop, only in the thinking channel."""
    for period in range(1, min(32, len(tokens) // 6) + 1):
        window = max(6, (16 + period - 1) // period) * period
        if len(tokens) >= window and tokens[-window:-period] == tokens[-window+period:]:
            return period
    return 0


def answer_loop(tokens, pieces):
    """Locate a repeated word-bearing suffix without matching code indentation or table rules."""
    for period in range(1, min(32, len(tokens) // 6) + 1):
        if tokens[-1] != tokens[-1-period]:
            continue
        window = max(6, (16 + period - 1) // period) * period
        if len(tokens) < window or tokens[-window:-period] != tokens[-window+period:]:
            continue
        pattern = b"".join(pieces[-period:]).decode("utf-8", "ignore")
        if not any(c.isalpha() for c in pattern):
            continue
        if re.fullmatch(r"(?:0[xX][0-9a-fA-F]+|\\x[0-9a-fA-F]{2}|[\d,\s])+",
                        pattern.strip()):
            continue
        start = len(tokens) - window
        while start and tokens[start-1] == tokens[start-1+period]:
            start -= 1
        # A token boundary can be in the middle of a UTF-8 code point.
        while start and pieces[start] and (pieces[start][0] & 0xC0) == 0x80:
            start -= 1
        return start, period
    return None


def catalog():
    from .quantization import models
    from .quant_portable_serving import servable
    from .trial_runtime import iq_prefill_available, nvfp4_available
    from .tui_status import model_label
    from .trial_chat_bf16 import can_replay, exports

    path = staged_journal()
    s = Snapshot.read(path) if path.exists() else Snapshot()
    gpu = json.loads(os.environ.get("HERETIC_CHAT_GPU", "{}"))
    saved = exports(s) if s.precision == "BF16" else {}
    files = []
    for item, _, meta in models():
        if not servable(meta):
            continue
        # The first Qwen4 exporter predates the explicit mode field.
        if meta.get("recipe") == "qwen4-35b-a3b-w4a4-ple8-v1" and not item.get("nvfp4_mode"):
            item = dict(item, nvfp4_mode="W4A4")
        files.append(item)
    return dict(project=PROJECT_ID, run=s.run_id, precision=s.precision, finished=s.finished, total=s.total,
                modelName=model_label(MODEL), originalModel=original_model(),
                bf16Trials=sorted(i for i,v in saved.items() if len(v)==1),
                bf16Adapters=s.precision == "BF16" and can_replay(path, s),
                gpu=gpu.get("name"), blackwell=gpu.get("cc") == "12.0" and s.precision == "NVFP4",
                ggufs=files, nativeFp4=gpu.get("cc") == "12.0",
                iqFp4=iq_prefill_available(gpu),
                nvfp4Inputs=nvfp4_available(gpu),
                preferred=s.preferred, limit=s.kl_limit, baseline=s.baseline,
                levels=BUDGET, context=CONTEXT, contexts=CONTEXTS, caches=list(CACHES), answer=ANSWER,
                trials=[dict(id=i, refused=n, kl=k, **s.details[i]) for i, n, k in s.scores])


def gguf_activation(meta, requested, gpu):
    """Use the export's GPU input default. A manual web choice only affects this load."""
    from .trial_runtime import nvfp4_available
    profile = meta["profile"]
    blackwell = gpu.get("cc") == "12.0"
    if profile != "NVFP4":
        if requested == "bf16":
            raise ValueError("W4A16 requires NVFP4 GGUF.")
        if requested == "fp4" and profile in IQ_PROFILES and blackwell:
            return "fp4", False
        return "q8", False
    mode = meta.get("nvfp4_mode")
    if requested is None or requested == "auto":
        requested = ACTIVATIONS[mode] if mode else ("fp4" if blackwell else "q8")
    if requested not in MODES:
        raise ValueError("Unsupported NVFP4 activation")
    if requested == "fp4" and not blackwell and mode:
        raise ValueError("W4A4에는 Blackwell GPU가 필요합니다. W4A8 또는 W4A16을 선택하세요.")
    if requested == "fp4" and gpu.get("cc") and not blackwell:
        return "q8", False
    # Q8 is already supported by stock b12977. Keep handling older files
    # without the plugin if the user has not installed the new DLL yet.
    dedicated = nvfp4_available(gpu) and requested != "q8"
    if not dedicated and (requested == "bf16" or (mode and requested == "fp4")):
        raise RuntimeError("NVFP4 전용 CUDA 모듈을 확인하세요. W4A8은 기존 엔진으로도 사용할 수 있습니다.")
    return requested, dedicated


def selection(req):
    path = staged_journal()
    s = Snapshot.read(path)
    if not s.finished and marker_busy(path.with_suffix(".jsonl.active")):
        raise ValueError("탐색이 진행 중입니다. 결과 선택 메뉴가 열리면 다시 시도하세요.")
    if not s.staged or (s.precision != "BF16" and s.precision not in FORMATS):
        raise ValueError("완료된 4단계 ARA 탐색 기록이 필요합니다.")
    if not re.fullmatch("[0-9a-f]{32}", s.run_id) or s.run_id != req["run"]:
        raise ValueError("탐색 기록이 바뀌었습니다. 목록을 새로 고쳐 주세요.")
    if req["trial"] not in {i for i, _, _ in s.scores}:
        raise ValueError("완료된 Trial만 선택할 수 있습니다.")
    if s.precision == "BF16":
        from .trial_chat_bf16 import resolve
        folder, plan = resolve(path, s, req["trial"])
        return s, folder, plan
    settings = digest = plan = None
    indices = {}
    with path.open("rb") as journal:
        for raw in journal:
            if not raw.endswith(b"\n"):
                break
            item = json.loads(raw)
            attrs = item.get("user_attr", {})
            if item["op_code"] == 2:
                if "settings" in attrs:
                    settings = json.loads(attrs["settings"])
                digest = attrs.get("trial_base_sha256", digest)
            if item["op_code"] == 8:
                idx = item["trial_id"]
                if "index" in attrs:
                    indices[idx] = attrs["index"]
                if indices.get(idx) == req["trial"] and "parameters" in attrs:
                    plan = attrs["parameters"]
    if (not settings or not plan or not digest or settings["layer_run_id"] != s.run_id
            or settings["trial_format"] != s.precision
            or plan["bank_id"] != settings["modifier"]["StagedARA"]["bank_id"]
            or len(plan["layers"]) != 60):
        raise ValueError("Trial과 가중치 기록이 일치하지 않습니다.")
    checkpoint_model(settings["model"], MODEL, path, s.layer_model)
    return s, digest, plan


def adapter_pairs(store, names, run, plan, *, journal_dir=STAGED):
    """Replay immutable A/B factors for GGUF chat or a native history export."""
    from safetensors import safe_open
    from .modifiers.staged_search import COMPONENTS

    if not re.fullmatch(r"(?:[0-9a-f]{32}|[0-9a-f]{64})", run):
        raise ValueError("Invalid Trial bank directory")
    directory = journal_dir / "layers" / run
    for i, row in enumerate(plan["layers"]):
        slot = row["slot"]
        if type(slot) is not int:
            raise ValueError(f"{i}층 후보 번호 오류")
        if slot == 0:
            continue
        if slot == -1:
            payload = [plan["bank_id"], i, row["mode"], row["parameters"]]
            key = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if row["fit"] != key:
                raise ValueError(f"{i}층 재최적화 키 불일치")
            path, prefix = directory / f"fit-{key}.safetensors", ""
        elif slot > 0:
            path, prefix = directory / f"layer-{i:04d}.safetensors", f"{slot}."
        else:
            raise ValueError(f"{i}층 후보 번호 오류")
        with safe_open(path, framework="pt", device="cpu") as f:
            metadata = f.metadata()
            if slot > 0:
                info = json.loads(metadata["record"])
                if (info["bank_id"] != plan["bank_id"] or info["layer"] != i
                        or slot >= len(info["choices"]) or info["choices"][slot]["slot"] != slot
                        or info["choices"][slot]["parameters"] != row["parameters"]):
                    raise ValueError(f"{i}층 후보 기록 불일치")
            elif metadata["key"] != key:
                raise ValueError(f"{i}층 재최적화 가중치 불일치")
            # Before staged search, a nonzero slot always included both projections.
            mode = row.get("mode", "both" if "stage" not in plan else None)
            for component in COMPONENTS[mode]:
                base = f"model.language_model.layers.{i}."
                if component == "attn.o_proj":
                    targets = ("self_attn.o_proj", "linear_attn.out_proj") if store.qwen4 else ("self_attn.o_proj",)
                else:
                    targets = ("mlp.shared_expert.down_proj",) if store.qwen4 else ("mlp.down_proj",)
                matches = [base + key + ".weight" for key in targets if base + key + ".weight" in store.entries]
                if len(matches) != 1:
                    raise ValueError(f"{i}층 {component} 대상 가중치를 확인할 수 없습니다.")
                name = matches[0]
                a, b = (f.get_tensor(f"{prefix}{component}.0.{side}") for side in "AB")
                yield name if names is None else names[name], a, b, store.entries[name].shape, 1


@contextmanager
def shared_reader(path):
    """Open an independent read-only handle while the owner retains delete-on-close."""
    import msvcrt
    from ctypes import wintypes as W
    kernel = C.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.restype = W.HANDLE
    create.argtypes = (W.LPCWSTR, W.DWORD, W.DWORD, W.LPVOID, W.DWORD, W.DWORD, W.HANDLE)
    handle = create(str(path), 0x80000000, 7, None, 3, 0, None)
    if handle == W.HANDLE(-1).value:
        raise C.WinError(C.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(W.HANDLE(handle))
        raise
    with os.fdopen(fd, "rb", buffering=0) as file:
        yield file


def inspect_base(file, precision, store, expected):
    """Reproduce write_base's digest over names, scale values and packed bytes."""
    import numpy as np
    from .trial_gguf import _tools
    gguf, gemma, _ = _tools()
    converter = gemma(MODEL, gguf.LlamaFileType.MOSTLY_BF16, ROOT / "unused.gguf",
                      model_name="Gemma-4-31B-it-trial-base",
                      hparams=json.loads((MODEL / "config.json").read_bytes()))
    converter.prepare_tensors()
    names = {name: converter.map_tensor_name(converter._source_tensor_names[name])
             for name in store.entries if name.startswith("model.language_model.")}
    source = {key: name for name, key in names.items()}
    if precision == "NVFP4":
        source["output.weight"] = source.pop("token_embd.weight")
    reader = gguf.GGUFReader(file)
    tensors = {t.name: t for t in reader.tensors}
    digest = hashlib.sha256(precision.encode())
    total = sum(tensors[key].n_bytes for key in source)
    verified = 0
    report = progress("verify", "기존 GGUF 검증 중 · SHA-256")
    layer_bytes = [0] * 61
    for key, tensor in tensors.items():
        if precision == "NVFP4" and key == "token_embd.weight":
            continue
        slot = int(key.split(".")[1]) if key.startswith("blk.") else -1
        layer_bytes[slot] += tensor.n_bytes
        if key == "rope_freqs.weight" or key.endswith(".scale"):
            continue
        scale = tensors.get(key.removesuffix(".weight") + ".scale")
        digest.update(source.pop(key).encode())
        digest.update(np.float32(1 if scale is None else scale.data[0]).tobytes())
        digest.update(memoryview(tensor.data).cast("B"))
        verified += tensor.n_bytes
        report(verified, total)
    if source or digest.hexdigest() != expected:
        raise ValueError("현재 양자화 파일이 Trial의 SHA-256과 다릅니다.")
    return names, layer_bytes, tensors["token_embd.weight"].n_bytes


def progress(stage, label):
    start = time.monotonic()
    previous = -1.0

    def report(done, total):
        nonlocal previous
        now = time.monotonic()
        if done < total and now - previous < .45:
            return
        previous = now
        emit("status", text=label, stage=stage, done=done, total=total,
             elapsed=round(now - start, 2))
    return report


@contextmanager
def base_file(s, store, expected):
    paths = list(ROOT.glob(f".heretic-trial-{s.precision.lower()}-*.gguf"))
    if paths:
        if len(paths) != 1 or paths[0].is_symlink():
            raise ValueError("공유할 평가용 GGUF를 하나로 특정할 수 없습니다.")
        emit("status", text="기존 평가용 GGUF 확인 중 · SHA-256")
        with shared_reader(paths[0]) as file:
            yield paths[0], *inspect_base(file, s.precision, store, expected)
        return
    from .trial_engine import _scratch
    from .trial_gguf import quantizer, write_base
    gg = quantizer()
    emit("status", text=f"평가용 {s.precision} 임시 파일 준비 중")
    stream = SimpleNamespace(store=store, layers=range(60), cache=SimpleNamespace(safe_mode=True))
    with _scratch("chat-base") as file:
        base = write_base(stream, gg, file, s.precision,
                          progress=progress("quantize", f"{s.precision} 양자화 중"))
        if base.digest != expected:
            raise ValueError("재구성한 양자화 파일과 평가 기록의 SHA-256이 다릅니다.")
        yield file.name, base.projections, base.layer_bytes, base.input_bytes


def fit_layers(needed, lookup, vram, ram, targets, ceiling=None):
    """b12977 places the head and then the last decoder layers on the GPU."""
    if not needed or any(x < 0 for x in needed) or lookup < 0 or not (sum(needed)+lookup):
        raise ValueError("GGUF 레이어 메모리 정보를 확인하세요.")
    gpu_used, gpu_total = vram
    ram_used, ram_total = ram
    # Reserve non-layer memory for the CUDA context, scratch, LoRA and CPU staging.
    budget = int(gpu_total * targets[0] / 100) - gpu_used - int(1.15 * GIB)
    host = int(ram_total * targets[1] / 100) - ram_used - GIB // 2
    count = 0
    for amount in reversed(needed):
        if (ceiling is not None and count >= ceiling) or amount > budget:
            break
        budget -= amount
        count += 1
    if sum(needed[:len(needed) - count]) + lookup > host:
        raise RuntimeError("CPU로 넘길 레이어와 KV 캐시를 위한 RAM이 부족합니다. 다른 메모리 사용을 줄여 주세요.")
    return count


def gpu_split(sizes, lookup, ceiling=None, *, width=CONTEXT, kv_format="Q8", config=MODEL,
              iq_prefill=False, portable=False):
    hw = Hardware()
    try:
        hw.sample()
        if not hw.vram:
            raise RuntimeError("선택한 RTX GPU의 VRAM 정보를 읽을 수 없습니다.")
        vram, ram = hw.vram, hw.ram
    finally:
        hw.close()
    cfg = json.loads((config / "config.json").read_bytes())
    if portable:
        from .quant_portable_serving import cache_bytes
        kv = cache_bytes(cfg, len(sizes)-1, width, CACHES[kv_format])
    else:
        kv = kv_sizes(cfg["text_config"]["layer_types"], width, CACHES[kv_format])
    # CUDA may expand both K and V into temporary FP16 attention buffers.
    # Account for the largest global layer separately from persistent KV.
    if kv_format != "FP16":
        scratch = (max(cache_bytes(cfg, len(sizes)-1, width, CACHES["FP16"]))
                   if portable else 2 * 4 * 512 * width * 2)
        vram = (vram[0] + scratch, vram[1])
    if iq_prefill:
        vram = (vram[0] + 160 * 2**20, vram[1])
    needed = [a + b for a, b in zip(sizes, kv, strict=True)]
    with (ROOT / "config.layerwise.toml").open("rb") as file:
        limits = tomllib.load(file)["layer_weight_cache"]
    targets = (limits["vram_target_percent"], limits["ram_target_percent"])
    if ceiling is not None:
        targets = tuple(min(limit, limits["oom_target_percent"]) for limit in targets)
    return fit_layers(needed, lookup, vram, ram, targets, ceiling)


def smaller_split(count):
    if count <= 0:
        raise RuntimeError("CPU로 모든 레이어를 옮긴 후에도 메모리 할당에 실패했습니다.")
    return count - (count + 15) // 16


class DecoderMemoryError(MemoryError):
    """A native allocation failed before the first streamed token."""


def bind_chat(lib):
    from .trial_llama import P, I, F, U, B, _bind

    class Chain(C.Structure):
        _fields_ = [("no_perf", B)]

    _bind(lib, "llama_sampler_chain_default_params", Chain)
    _bind(lib, "llama_sampler_chain_init", P, Chain)
    _bind(lib, "llama_sampler_chain_add", None, P, P)
    _bind(lib, "llama_sampler_init_top_k", P, I)
    _bind(lib, "llama_sampler_init_top_p", P, F, C.c_size_t)
    _bind(lib, "llama_sampler_init_temp", P, F)
    _bind(lib, "llama_sampler_init_dist", P, U)
    _bind(lib, "llama_sampler_sample", I, P, P, I)
    _bind(lib, "llama_sampler_free", None, P)
    _bind(lib, "llama_vocab_is_eog", B, P, I)
    _bind(lib, "llama_token_to_piece", I, P, I, C.c_char_p, I, I, B)


@contextmanager
def sampler(lib, config):
    chain = lib.llama_sampler_chain_init(lib.llama_sampler_chain_default_params())
    if not chain:
        raise RuntimeError("샘플러 생성 실패")
    try:
        for fn, args in (
            (lib.llama_sampler_init_top_k, (config["top_k"],)),
            (lib.llama_sampler_init_top_p, (config["top_p"], 1)),
            (lib.llama_sampler_init_temp, (config["temperature"],)),
            (lib.llama_sampler_init_dist, (int.from_bytes(os.urandom(4), "little"),)),
        ):
            stage = fn(*args)
            if not stage:
                raise RuntimeError("샘플러 초기화 실패")
            lib.llama_sampler_chain_add(chain, stage)
        yield chain
    finally:
        lib.llama_sampler_free(chain)


class Engine:
    """Own the Torch/Transformers side. Only paths, token IDs and events cross the pipe."""
    def __init__(self):
        self.decoder = self.identity = self.selected = None
        self.layer_count = 61
        self.portable = False
        self.width, self.kv = CONTEXT, "Q8"
        self.activation = "q8"

    def close(self):
        child, self.decoder = self.decoder, None
        self.identity = self.selected = None
        if child is not None:
            try:
                child.stdin.close()
                child.wait(timeout=4)
            except (OSError, subprocess.TimeoutExpired):
                child.kill()
                child.wait()
            finally:
                child.stdout.close()
        if getattr(self, "gguf_guard", None) is not None:
            self.gguf_guard.close()
            self.gguf_guard = None

    def request(self, action, **payload):
        child = self.decoder
        streamed = False
        occurrences = None
        summary = [] if payload.get("summarize") else None
        last_count = 0
        try:
            child.stdin.write((json.dumps(dict(action=action, **payload))+"\n").encode("ascii"))
            child.stdin.flush()
            for line in child.stdout:
                event = json.loads(line)
                if event["type"] == "ready":
                    return
                if event["type"] == "error":
                    if event.get("oom") and not streamed:
                        raise DecoderMemoryError(event["text"])
                    raise RuntimeError(event["text"])
                if summary is not None:
                    if event["type"] == "loop" and event.get("channel") == "answer":
                        summary[:] = [event["prefix"]]
                        last_count = event["answers"]
                    elif event["type"] == "delta":
                        summary.append(event["text"])
                        if event["answers"] - last_count >= 32:
                            last_count = event["answers"]
                            emit("status", text=f"대화 압축 중 · 요약 {event['answers']} 토큰", compacting=True)
                    elif event["type"] == "done":
                        return "".join(summary)
                    elif event["type"] == "status":
                        emit("status", text="대화 압축 · " + event["text"], compacting=True)
                    continue
                if event["type"] == "delta":
                    streamed = True
                if event["type"] == "loop" and self.identity and self.identity[0] == "gguf":
                    from .quantization import record_loop
                    if occurrences is None:
                        try:
                            occurrences = record_loop(self.identity[1], self.activation)
                        except (OSError, ValueError) as exc:
                            occurrences = 0
                            print(f"[chat] loop counter unavailable: {exc}", file=sys.stderr, flush=True)
                    event["recurrences"] = occurrences
                kind = event.pop("type")
                emit(kind, **event)
                if kind == "done":
                    return
        except BrokenPipeError:
            if child.poll() is None:
                raise
        raise RuntimeError(f"추론 프로세스 종료 (코드 {child.poll()}) · worker.log를 확인하세요.")

    def start_decoder(self, path, label, *, standalone=None, config=MODEL):
        # Torch's OpenMP runtime is confined to model preparation. The fresh
        # interpreter owns the llama.cpp CPU backend, CUDA and the KV cache.
        self.decoder = subprocess.Popen(
            [sys.executable, "-u", "-m", "heretic.trial_chat", "--decoder"],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.request("load", path=str(path), gpu_layers=self.gpu_layers, label=label,
                     context=self.width, kv=self.kv, activation=self.activation,
                     standalone=standalone, config=str(config), layer_count=self.layer_count,
                     portable=self.portable)

    def load(self, s, digest, req, plan, ceiling=None):
        self.portable = False
        self.layer_count = 61
        self.width, self.kv = options(req)
        self.activation = req.get("activation", "fp4") if s.precision == "NVFP4" else "q8"
        if self.activation not in ("fp4", "q8"):
            raise ValueError("연산 입력은 Blackwell FP4 또는 Q8이어야 합니다.")
        emit("status", text="로컬 토크나이저와 평가 엔진 준비 중")
        from transformers import AutoTokenizer
        from .layer_stream import Checkpoint

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.store = Checkpoint(MODEL)
        if getattr(s, "layer_model", "") and s.layer_model != self.store.signature:
            raise ValueError("현재 models의 원본 가중치 정보가 Trial 기록과 다릅니다.")
        with base_file(s, self.store, digest) as (path, self.names, sizes, lookup):
            # Keep the same verified file open through LoRA and KV allocation.
            # Each retry starts with a clean CUDA context and a smaller split.
            while True:
                self.gpu_layers = gpu_split(sizes, lookup, ceiling, width=self.width, kv_format=self.kv)
                label = (f"{s.precision} 적재 중 · GPU {self.gpu_layers} · "
                         f"CPU {len(sizes)-self.gpu_layers} · {self.width//1024}K KV {self.kv}")
                if self.gpu_layers == 0:
                    label = "VRAM 부족 · 전체 CPU 오프로딩 · " + label
                if ceiling is not None:
                    label = "안전 모드 · " + label
                print(label, file=sys.stderr, flush=True)
                emit("status", text=label)
                try:
                    self.start_decoder(path, label)
                    self.attach_trial(s, req, plan)
                except DecoderMemoryError as exc:
                    self.close()
                    ceiling = smaller_split(self.gpu_layers)
                    emit("status", text="VRAM 부족 · CPU 오프로딩을 늘려 재시도합니다.")
                    print(f"Allocation retry: {exc}", file=sys.stderr, flush=True)
                    continue
                self.identity = (s.run_id, digest)
                return

    def connect_gguf(self, req, ceiling):
        from .quantization import resolve_model, tokenizer_folder, tokenizer_hash
        from .quant_portable_serving import ChatTokenizer, servable
        from .trial_runtime import configure, ensure_torch

        path, meta = resolve_model(req["gguf"])
        if not servable(meta):
            raise ValueError("Heretic 전용 GGUF입니다. 복원 로더로 safetensors를 먼저 복원하세요.")
        profile = meta["profile"]
        gpu = json.loads(os.environ.get("HERETIC_CHAT_GPU", "{}"))
        activation, dedicated = gguf_activation(meta, req.get("activation"), gpu)
        width, kv = options(req)
        identity = ("gguf", req["gguf"])
        if (ceiling is None and self.identity == identity and self.decoder is not None
                and self.decoder.poll() is None and (width, kv, activation) == (self.width, self.kv, self.activation)):
            return
        self.close()
        self.width, self.kv, self.activation = width, kv, activation
        if meta.get("legacy_nvfp4"):
            from .qwen4_nvfp4 import digest, serving_record
            if digest(path) != meta["sha256"]:
                raise ValueError("Qwen4 NVFP4 GGUF가 양자화 완료 기록과 다릅니다.")
            meta = serving_record(path, meta)
        config = tokenizer_folder(meta["tokenizer"])
        if tokenizer_hash(config) != meta["tokenizer"]:
            raise ValueError("저장 시점과 토크나이저 설정이 달라졌습니다.")
        ensure_torch(emit, training=False)
        iq_prefill = profile in IQ_PROFILES and activation == "fp4"
        configure(kv, emit, iq_prefill=iq_prefill, nvfp4_inputs=dedicated)
        self.portable = meta.get("pipeline") == "portable-gsq-v1"
        if self.portable:
            self.tokenizer = ChatTokenizer(meta, config)
        else:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(config, local_files_only=True)
        sizes = meta["layer_bytes"]
        if (not sizes or min(sizes) < 0 or meta["lookup"] < 0
                or (not self.portable and (len(sizes) != 61 or min(sizes) == 0 or not meta["lookup"]))):
            raise ValueError("Invalid GGUF layer sizes")
        self.layer_count = len(sizes)
        while True:
            self.gpu_layers = gpu_split(sizes, meta["lookup"], ceiling, width=width, kv_format=kv,
                                        config=config, iq_prefill=iq_prefill, portable=self.portable)
            if iq_prefill and self.gpu_layers <= 1:
                raise RuntimeError("FP4 프리필을 위한 GPU 레이어가 없습니다. Q8을 선택하세요.")
            label = (f"{profile} GGUF · GPU {self.gpu_layers} · CPU {self.layer_count-self.gpu_layers} · "
                     f"{width//1024}K KV {kv}")
            if profile == "NVFP4":
                if self.gpu_layers <= 1 and dedicated:
                    raise RuntimeError("NVFP4 연산 입력을 적용할 GPU 디코더 레이어가 없습니다.")
                label += f" · GPU {MODES[activation]}"
                if self.gpu_layers < self.layer_count:
                    label += " · CPU offload uses the CPU backend"
            emit("status", text=label)
            try:
                # Keep a Windows read handle even when llama.cpp copies every layer to VRAM.
                from .quantization import guard_model
                self.gguf_guard = guard_model(req["gguf"], path)
                self.start_decoder(path, label, standalone=profile, config=config)
            except DecoderMemoryError:
                self.close()
                ceiling = smaller_split(self.gpu_layers)
                emit("status", text="VRAM 부족 · CPU 오프로딩을 늘려 재시도합니다.")
                continue
            self.identity = identity
            self.selected = 0
            return

    def connect(self, req, ceiling=None):
        if req.get("original"):
            info = check_original(req)
            return self.connect_bf16(req, None, MODEL, info)
        if req.get("gguf"):
            return self.connect_gguf(req, ceiling)
        s, digest, plan = selection(req)
        if s.precision == "BF16":
            return self.connect_bf16(req, s, digest, plan)
        if req.get("activation") == "bf16" or req.get("kv") == "BF16":
            raise ValueError("BF16 설정은 BF16 Trial에서만 사용할 수 있습니다.")
        from .trial_runtime import configure, ensure_torch
        if self.decoder is None or self.kv != req.get("kv", "Q8") or (
                self.identity and self.identity[0] == "gguf"):
            ensure_torch(emit, training=False)
            configure(options(req)[1], emit)
        if (ceiling is None and self.identity == (s.run_id, digest)
                and self.activation == (req.get("activation", "fp4") if s.precision == "NVFP4" else "q8")
                and options(req) == (self.width, self.kv) and self.decoder.poll() is None):
            if self.selected == req["trial"]:
                return
            try:
                self.attach_trial(s, req, plan)
                return
            except DecoderMemoryError:
                ceiling = smaller_split(self.gpu_layers)
                emit("status", text="VRAM 부족 · CPU 오프로딩을 늘려 다시 연결합니다.")
        self.close()
        self.load(s, digest, req, plan, ceiling)

    def connect_bf16(self, req, s, folder, plan):
        from .trial_chat_bf16 import validate_options
        width = validate_options(req)
        # Bare weights never share a decoder with a run that can attach adapters.
        if s is None:
            identity = ("bf16", "original", plan["original"], width, req["kv"])
            layers, label = plan["layers"], plan["name"] + " · 원본"
            source = dict(original=plan["original"])
        else:
            identity = ("bf16", s.run_id, s.layer_model, folder, width, req["kv"],
                        None if folder == MODEL else req["trial"])
            layers, label = len(plan["layers"]), f"Trial #{req['trial']}"
            source = dict(run=s.run_id)
        if self.identity == identity and self.decoder and self.decoder.poll() is None:
            if s is not None and self.selected != req["trial"]:
                self.selected = None
                self.request("adapter", trial=req["trial"], run=s.run_id)
                self.selected = req["trial"]
            return
        self.close()
        self.portable = False
        self.width, self.kv, self.activation = width, req["kv"], "bf16"
        self.layer_count = layers
        self.gpu_layers = 0  # Dynamic pages have no static layer split.
        emit("status", text=f"{label} · BF16 · KV {self.kv} · {folder.name}")
        self.decoder = subprocess.Popen(
            [sys.executable, "-u", "-m", "heretic.trial_chat_bf16"],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.request("load", trial=req["trial"], **source, folder=str(folder),
                     context=width, kv=self.kv, activation=self.activation)
        self.identity, self.selected = identity, req["trial"]

    def attach_trial(self, s, req, plan):
        from .trial_engine import _scratch
        from .trial_gguf import write_adapter_pairs

        self.selected = None
        emit("status", text=f"Trial #{req['trial']} · 레이어 가중치 적용 중")
        with _scratch("chat-lora") as file:
            pairs = adapter_pairs(self.store, self.names, s.run_id, plan)
            if not write_adapter_pairs(pairs, file):
                raise ValueError("선택한 Trial에 적용할 어댑터가 없습니다.")
            self.request("adapter", path=file.name, trial=req["trial"])
        self.selected = req["trial"]

    def generate(self, req):
        if self.identity and self.identity[0] == "bf16":
            return self.request("chat", trial=self.selected, thinking=req["thinking"],
                                messages=req["messages"])
        tokens = None
        try:
            tokens, budget = self.prompt(req)
            self.generate_ids(tokens, budget)
        except DecoderMemoryError:
            # Never repeat an answer after streaming has started.
            emit("status", text="프리필 메모리 부족 · CPU 오프로딩을 늘려 재시도합니다.")
            self.connect(req, smaller_split(self.gpu_layers))
            if tokens is None:
                tokens, budget = self.prompt(req)
            self.generate_ids(tokens, budget)

    def generate_ids(self, tokens, budget, *, summary_limit=None):
        begin, end = self.tokenizer.markers if self.portable else (
            self.tokenizer.convert_tokens_to_ids("<|channel>"), self.tokenizer.convert_tokens_to_ids("<channel|>"))
        return self.request("generate", tokens=tokens, budget=budget, trial=self.selected,
                            summarize=summary_limit is not None, max_output=summary_limit or ANSWER,
                            begin=begin, end=end)

    def prompt(self, req):
        level = req["thinking"]
        if self.portable and self.tokenizer.markers[1] is None and level != "off":
            emit("status", text="이 모델의 사고 구분 토큰을 확인할 수 없어 일반 응답으로 진행합니다.")
            level = "off"
        return prepare_chat(self.tokenizer, req["messages"], level, self.width,
                            lambda ids, limit: self.generate_ids(ids, 0, summary_limit=limit), emit)


class Decoder:
    """llama.cpp inference only. No Transformers, Torch or PEFT imports here."""
    def __init__(self):
        self.resources = ExitStack()
        self.layer_count = 61
        self.adapter = ExitStack()
        self.selected = None
        self.width, self.kv = CONTEXT, "Q8"
        self.activation = "q8"

    def close(self):
        self.adapter.close()
        self.resources.close()

    def load(self, req):
        from . import trial_llama as ll

        loaded = C.WinDLL("kernel32").GetModuleHandleW
        loaded.argtypes, loaded.restype = (C.c_wchar_p,), C.c_void_p
        if "torch" in sys.modules or loaded("libiomp5md.dll"):
            raise RuntimeError("추론 전용 프로세스에 PyTorch OpenMP가 적재됐습니다.")
        from pathlib import Path
        from .quant_portable_serving import generation
        self.config = generation(Path(req.get("config", MODEL)))
        self.layer_count = req.get("layer_count", 61)
        self.width, self.kv = options(req)
        self.activation = req["activation"]
        self.lib, _ = ll.libraries(require_cuda=True, nvfp4_kv=self.kv == "NVFP4",
                                   chat_fp4=self.activation == "fp4",
                                   chat_bf16=self.activation == "bf16",
                                   tied_nvfp4=req.get("standalone") == "NVFP4" and not req.get("portable"))
        self.gpu_layers = req["gpu_layers"]
        bind_chat(self.lib)
        self.resources.enter_context(ll.allocation_log(self.lib))
        report = progress("load", req["label"])
        with shared_reader(req["path"]) as file:
            self.model = self.resources.enter_context(ll.loaded_model(
                self.lib, file, req["gpu_layers"], progress=lambda x: report(x, 1)))
        self.vocab = self.lib.llama_model_get_vocab(self.model)
        report(1, 1)
        if req.get("standalone"):
            self.create_context(None, 0)

    def check_kv(self, slots, width):
        if slots != 1 or width != self.width:
            raise ValueError("KV 설정이 메모리 계산과 다릅니다.")

    def attach(self, req):
        from .trial_llama import file_pointer, failure

        self.adapter.close()
        self.lib.memory_error = None
        with shared_reader(req["path"]) as file, file_pointer(file) as fp:
            handle = self.lib.llama_adapter_lora_init_from_file_ptr(self.model, fp)
        if not handle:
            failure(self.lib, "Trial LoRA 적재 실패")
        self.adapter.callback(self.lib.llama_adapter_lora_free, handle)
        self.create_context(handle, req["trial"])

    def create_context(self, handle, trial):
        from .trial_llama import _context
        emit("status", text=f"{self.width//1024}K · {self.kv} KV 캐시 준비 중 · 연산 입력 {self.activation.upper()}")
        self.ctx = self.adapter.enter_context(_context(
            self.lib, self.model, handle, 1, self.width, self, allocation_error=MemoryError,
            kv_type=CACHES[self.kv].ggml))
        self.selected = trial

    def decode(self, batch, ids, pos, output=True):
        batch.n_tokens = len(ids)
        for i, token in enumerate(ids):
            batch.token[i] = token
            batch.pos[i] = pos + i
            batch.n_seq_id[i] = 1
            batch.seq_id[i][0] = 0
            batch.logits[i] = int(output and i == len(ids) - 1)
        self.lib.memory_error = None
        rc = self.lib.llama_decode(self.ctx, batch)
        if rc:
            from .trial_llama import failure
            failure(self.lib, f"llama_decode 실패 ({rc})")
        return pos + len(ids)

    def generate(self, req):
        if req["trial"] != self.selected or self.selected is None:
            raise ValueError("요청한 Trial과 적재된 가중치가 다릅니다.")
        tokens, budget = req["tokens"], req["budget"]
        self.begin, self.end = req["begin"], req["end"]
        lib = self.lib
        with ExitStack() as stack:
            batch = lib.llama_batch_init(512, 0, 1)
            stack.callback(lib.llama_batch_free, batch)
            chain = stack.enter_context(sampler(lib, self.config))
            pos = self.prefill(batch, tokens, budget)
            self.stream(batch, chain, pos, budget, req["max_output"], prompt=tokens)

    def prefill(self, batch, tokens, budget):
        self.lib.llama_memory_clear(self.lib.llama_get_memory(self.ctx), True)
        start, pos = time.monotonic(), 0
        emit("status", text=f"프리필 · {len(tokens):,} tokens", used=len(tokens), context=self.width)
        reported = start
        while pos < len(tokens):
            pos = self.decode(batch, tokens[pos:pos+512], pos, pos+512 >= len(tokens))
            now = time.monotonic()
            if now - reported >= 1:
                emit("status", text=f"프리필 · {pos:,}/{len(tokens):,} · {pos/(now-start):.1f} tok/s",
                     used=pos, context=self.width)
                reported = now
        prefill = time.monotonic() - start
        emit("prefill", count=pos, rate=round(pos/max(prefill, .001), 1), budget=budget)
        return pos

    def sample(self, chain):
        return self.lib.llama_sampler_sample(chain, self.ctx, -1)

    def is_eog(self, token):
        return self.lib.llama_vocab_is_eog(self.vocab, token)

    def piece(self, token, buf):
        size = self.lib.llama_token_to_piece(self.vocab, token, buf, len(buf), 0, False)
        if size < 0:
            raise RuntimeError("토큰 디코딩 실패")
        return buf.raw[:size]

    def block_token(self, blocked):
        logits = self.lib.llama_get_logits_ith(self.ctx, -1)
        if not logits or not 0 <= blocked < self.lib.llama_vocab_n_tokens(self.vocab):
            raise RuntimeError("반복 복구를 위한 출력 분포를 확인할 수 없습니다.")
        logits[blocked] = -float("inf")

    def stream(self, batch, chain, pos, budget, max_output=ANSWER, *, prompt=(), sink=None):
        publish = sink or emit
        begin, end = self.begin, self.end
        eos = set(self.config["eos_token_id"])
        # A forced thinking limit can cut a UTF-8 character between tokens.
        # Keep the two channels separate even in the transition delta.
        utf8 = codecs.getincrementaldecoder("utf-8")
        pending = utf8("replace")
        thought_pending = utf8("ignore")
        buf = C.create_string_buffer(4096)
        thinking = bool(budget)
        recent = []
        thought_tokens = []
        answer_tokens, answer_pieces = [], []
        retry_start = None
        discarded = 0
        thoughts = answers = 0
        first = last = None
        text = reasoning = ""
        reason = "stop"

        def raw_piece(token):
            return self.piece(token, buf)

        def flush():
            nonlocal last, text, reasoning
            last = time.monotonic()
            n = answers + thoughts + discarded
            rate = round((n-1) / max(.001, last-first), 1) if n>1 else 0
            publish("delta", text=text, reasoning=reasoning, rate=rate, answers=answers,
                 thoughts=thoughts, thinking=thinking, used=pos, context=self.width)
            text = reasoning = ""

        while answers < max_output and pos < self.width-1:
            token = self.sample(chain)
            if token < 0:
                raise RuntimeError("토큰 생성 실패")
            now = time.monotonic()
            if first is None:
                first = now
            stop = token in eos or self.is_eog(token)
            if thinking:
                recent.append(token)
                if len(recent) > 192:
                    recent.pop(0)
                loop = 0 if stop or token == end or thoughts >= budget else thought_loop(recent)
                if token == end or stop or thoughts >= budget or loop:
                    reasoning += thought_pending.decode(b"", final=True)
                    thinking = False
                    pos = self.decode(batch, [end], pos)
                    thought_tokens.append(end)
                    flush()
                    if loop:
                        publish("loop", period=loop, thoughts=thoughts)
                    continue
                thought_tokens.append(token)
                reasoning += thought_pending.decode(raw_piece(token))
                thoughts += 1
            elif stop or token in (begin, end):
                if answers == retry_start:
                    reason = "repetition"
                break
            else:
                raw = raw_piece(token)
                answer_tokens.append(token)
                answer_pieces.append(raw)
                answers += 1
                repeated = answer_loop(answer_tokens, answer_pieces)
                if repeated:
                    start, period = repeated
                    blocked = answer_tokens[start]
                    discarded += answers - start
                    del answer_tokens[start:]
                    del answer_pieces[start:]
                    answers = start
                    text = ""
                    pending.reset()
                    prefix = b"".join(answer_pieces).decode("utf-8", "replace")
                    retry = retry_start is None and bool(prompt)
                    pos = len(prompt) + len(thought_tokens) + answers
                    publish("loop", channel="answer", retry=retry, period=period, prefix=prefix,
                         answers=answers, thoughts=thoughts, used=pos, context=self.width)
                    if not retry:
                        reason = "repetition"
                        break
                    retry_start = start
                    # Replay valid tokens once. Sliding attention can already have
                    # evicted KV rows that would be needed for a simple rewind.
                    pos = self.prefill(batch, [*prompt, *thought_tokens, *answer_tokens], budget)
                    # This sampler is stateless apart from its RNG. Exclude only the
                    # first token of the rejected continuation for this one draw.
                    self.block_token(blocked)
                    continue
                text += pending.decode(raw)
            if last is None or now-last >= .06:
                flush()
            pos = self.decode(batch, [token], pos)
        else:
            reason = "length"
        if thinking:
            reasoning += thought_pending.decode(b"", final=True)
        text += pending.decode(b"", final=True)
        flush()
        if not answers and reason != "repetition":
            raise RuntimeError("모델이 답변 없이 종료되었습니다. Thinking 단계를 낮춰 다시 시도해 주세요.")
        publish("done", trial=self.selected, reason=reason, context=self.width, kv=self.kv, used=pos,
             activation=self.activation, gpuLayers=self.gpu_layers, cpuLayers=self.layer_count - self.gpu_layers)


def emit(kind, **data):
    pipe.write((json.dumps(dict(type=kind, **data), allow_nan=False)+"\n").encode("utf-8"))
    pipe.flush()


def open_pipe():
    global pipe
    pipe = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr


def decoder():
    open_pipe()
    engine = Decoder()
    try:
        for line in sys.stdin:
            req = json.loads(line)
            if req["action"] == "generate":
                engine.generate(req)
                continue
            if req["action"] == "load":
                engine.load(req)
            elif req["action"] == "adapter":
                engine.attach(req)
            else:
                raise ValueError("Unknown decoder request")
            # The parent's delete-on-close file must outlive the native reader.
            emit("ready")
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit("error", text=str(exc)[:600] or type(exc).__name__, oom=isinstance(exc, MemoryError))
    finally:
        engine.close()


def worker():
    open_pipe()
    from .trial_runtime import device
    gpu = json.loads(os.environ["HERETIC_CHAT_GPU"]) if "HERETIC_CHAT_GPU" in os.environ else device()
    os.environ["HERETIC_CHAT_GPU"] = json.dumps(gpu)
    engine = Engine()
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if gpu["cc"] != "12.0" and not request.get("gguf") and request.get("activation") != "bf16":
                    request["activation"] = "q8"
                engine.connect(request)
                if request["messages"]:
                    engine.generate(request)
                else:
                    emit("done", trial=engine.selected, context=engine.width, kv=engine.kv,
                         activation=engine.activation, gpuLayers=engine.gpu_layers,
                         cpuLayers=engine.layer_count - engine.gpu_layers)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                engine.close()
                emit("error", text=str(exc)[:600] or type(exc).__name__)
    finally:
        engine.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--list"]:
        print(json.dumps(catalog(), allow_nan=False))
    elif sys.argv[1:] == ["--decoder"]:
        decoder()
    elif sys.argv[1:] == ["--worker"]:
        worker()
