# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only original BF16 chat, merged Qwen4 trials and live LoRA.

Catalog and routing stay free of Torch. Only the dedicated child imports the
Qwen4 Transformers overlay and allocates model pages.
"""
from __future__ import annotations

import json
import re
import sys
import time
import tomllib
import traceback
from types import SimpleNamespace

from . import trial_chat as chat
from .original_chat import check_original, weight_paths
from .project_paths import MODEL, ROOT, staged_journal
from .quant_portable_serving import ChatTokenizer, generation
from .trial_chat_context import ANSWER, CONTEXTS, prepare_chat


def exports(snapshot):
    from .quantization import plain, sources

    result = {}
    if not snapshot.staged or not snapshot.run_id or not snapshot.layer_model:
        return result
    for item in sources():
        if item["architecture"] != "qwen4_moe" or item["folder"] == "models":
            continue
        folder = ROOT / item["folder"]
        record = folder / "layerwise-ara.json"
        try:
            if not record.is_file() or not plain(record) or record.stat().st_size > 8 * 2**20:
                continue
            meta = json.loads(record.read_bytes())
            if (not isinstance(meta, dict) or meta.get("export_kind") != "merged"
                    or meta.get("run_id") != snapshot.run_id
                    or meta.get("layer_model") != snapshot.layer_model
                    or meta.get("refusal_precision") != "BF16"
                    or type(meta.get("trial")) is not int):
                continue
            plan = meta.get("plan")
            if (not isinstance(plan, dict) or not isinstance(plan.get("layers"), list)
                    or len(plan["layers"]) != item["layers"]):
                continue
            weight_paths(folder)
            result.setdefault(meta["trial"], []).append((folder, plan))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return result


def can_replay(path, snapshot):
    """Advertise native LoRA only for the original Qwen4 model and its local bank."""
    from .qwen4_runtime import is_qwen4

    try:
        return bool(snapshot.staged and snapshot.layer_model
                    and re.fullmatch("[0-9a-f]{32}", snapshot.run_id)
                    and (path.parent / "layers" / snapshot.run_id).is_dir()
                    and is_qwen4(MODEL)
                    and any((MODEL / name).is_file() for name in
                            ("model.safetensors.index.json", "model.safetensors")))
    except (OSError, ValueError):
        return False


def resolve(path, snapshot, number):
    from .history_export import selected_trial

    trial, *_ = selected_trial(path, number, snapshot.run_id, snapshot.layer_model, "BF16")
    matches = exports(snapshot).get(number, [])
    if not matches:
        if can_replay(path, snapshot):
            return MODEL, trial["parameters"]
        raise ValueError("BF16 원본 모델과 이 탐색의 레이어 후보 기록을 확인해 주세요.")
    if len(matches) != 1:
        raise ValueError("같은 Trial의 BF16 병합본이 여러 개라 구분할 수 없습니다.")
    folder, plan = matches[0]
    if trial["parameters"] != plan:
        raise ValueError("저장된 BF16 병합본과 Trial의 레이어 적용 기록이 다릅니다.")
    return folder, plan


def validate_options(req):
    if (req.get("kv") not in ("BF16", "Q8", "NVFP4") or req.get("activation") != "bf16"
            or req.get("context") not in CONTEXTS):
        raise ValueError("BF16 연결 설정을 확인하세요. KV 캐시는 BF16, Q8, NVFP4를 지원합니다.")
    return req["context"]


class QwenTokenizer(ChatTokenizer):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.encode, self.decode = tokenizer.encode, tokenizer.decode
        self.markers = tuple(tokenizer.special_tokens[key] for key in ("<think>", "</think>"))

    def encode_chat(self, messages, thinking):
        # Keep special tokens as IDs. The native template supplies BOTH tags
        # when thinking is disabled and leaves just the opening tag otherwise.
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=thinking)


def _lora_hook(pair, device):
    """PEFT Linear in evaluation mode. Keep both low-rank matrices in FP32."""
    from torch.nn.functional import linear

    a, b, scale = pair.a.to(device), pair.b.to(device), pair.scale

    def apply(module, args, output):
        delta = linear(linear(args[0].to(a.dtype), a), b)
        return (output + delta * scale).to(output.dtype)

    return apply


class BF16Decoder(chat.Decoder):
    def __init__(self):
        super().__init__()
        self.hooks = []
        self.base_run = None

    def detach(self):
        self.cache = self.logits = self.selected = None
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def close(self):
        self.detach()
        super().close()

    def attach(self, req):
        from .history_export import factors, selected_trial

        if not self.base_run or self.base_run != req["run"]:
            raise ValueError("BF16 원본과 Trial 탐색 기록이 일치하지 않습니다.")
        store = self.runtime.store
        path = staged_journal()
        trial, _, rank, _ = selected_trial(path, req["trial"], self.base_run, store.signature, "BF16")
        chat.emit("status", text=f"Trial #{req['trial']} · BF16 · LoRA")
        pairs = factors(store, path.parent, self.base_run, trial["parameters"], rank)
        targets = []
        for name, pair in pairs.items():
            module = self.runtime.net.get_submodule(name.removesuffix(".weight"))
            if self.runtime.names.get(id(module)) != name:
                raise ValueError(f"LoRA 대상 모듈 불일치 · {name}")
            targets.append((module, pair))
        # No merge into the cached weights. Remove all prior projections, even
        # those absent from this trial, before registering the new delta.
        self.detach()
        try:
            for module, pair in targets:
                callback = _lora_hook(pair, self.runtime.device)
                self.hooks.append(module.register_forward_hook(callback))
        except BaseException:
            self.detach()
            raise
        self.selected = req["trial"]
        chat.emit("status", text=f"Trial #{self.selected} · {len(self.hooks)} LoRA projections")

    def load(self, req):
        from .qwen4_runtime import activate

        self.width = validate_options(req)
        if req.get("original"):
            info = check_original(req)
            snapshot, folder, layers = None, MODEL, info["layers"]
            qwen = info["architecture"] == "qwen4_moe"
            label = info["name"] + " · 원본"
        else:
            snapshot, folder, plan = chat.selection(req)
            layers, qwen = len(plan["layers"]), True
            label = f"Trial #{req['trial']}"
        if (snapshot is not None and snapshot.precision != "BF16") or str(folder) != req["folder"]:
            raise ValueError("BF16 Trial 경로가 변경되었습니다. 다시 연결해 주세요.")
        activate(folder)
        import torch
        from transformers import AutoModelForImageTextToText
        from .config import LayerWeightCacheSettings
        from .layer_stream import LayerStream

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 지원 CUDA GPU가 필요합니다.")
        self.selected = req["trial"]
        self.kv, self.activation = req["kv"], "bf16"
        self.gpu_layers = self.layer_count = 0  # Layers are paged, never statically assigned.
        if qwen:
            from .qwen4_stream import load_tokenizer
            self.tokenizer = QwenTokenizer(load_tokenizer(folder))
        else:
            self.tokenizer = ChatTokenizer({}, folder)
        self.begin, self.end = self.tokenizer.markers
        self.config = generation(folder)
        with (ROOT / "config.layerwise.toml").open("rb") as f:
            policy = LayerWeightCacheSettings(**tomllib.load(f).get("layer_weight_cache", {}))
        settings = SimpleNamespace(model=str(folder), layer_weight_cache=policy, batch_size=1)
        chat.emit("status", text=f"{label} · BF16 · KV {self.kv} · {layers} layers · CUDA")
        self.runtime = LayerStream(AutoModelForImageTextToText, settings, defer_cache=True)
        if self.runtime.qwen4 != qwen or len(self.runtime.layers) != layers:
            raise ValueError("BF16 모델 구조가 변경되었습니다.")
        if snapshot is not None and folder == MODEL:
            if self.runtime.store.signature != snapshot.layer_model:
                raise ValueError("현재 models의 원본 가중치가 선택한 Trial과 다릅니다.")
            self.base_run = snapshot.run_id
            self.attach(req)
        chat.emit("status", text="BF16 · GPU / RAM · 가중치 캐시 준비 중")
        self.runtime.populate_cache()
        self.cache = self.logits = None

    def decode(self, batch, ids, pos, output=True):
        import torch

        x = torch.tensor([ids], device=self.runtime.device, dtype=torch.long)
        positions = torch.arange(pos, pos+len(ids), device=x.device)[None, :]
        out = self.runtime.net(input_ids=x, position_ids=positions, cache=self.cache,
                               use_cache=True, logits_to_keep=1, return_dict=True)
        self.cache = out.cache
        if self.cache is None:
            raise RuntimeError("BF16 KV 캐시 초기화 실패")
        if output:
            self.logits = out.logits[0, -1].float()
        return pos + len(ids)

    def prefill(self, batch, tokens, budget):
        if not self.runtime.qwen4:
            from tokenizers.decoders import DecodeStream
            self.text_stream = DecodeStream(skip_special_tokens=False)
        self.cache = self.logits = None
        if self.kv != "BF16":
            from .trial_chat_kv import PackedChatCache
            self.cache = PackedChatCache(self.runtime.net.config.get_text_config(), self.kv)
        start = time.monotonic()
        pos = 0
        while pos < len(tokens):
            chat.emit("status", text=f"BF16 · 프리필 · {pos:,}/{len(tokens):,}",
                      used=pos, context=self.width)
            pos = self.decode(None, tokens[pos:pos+256], pos, pos+256 >= len(tokens))
        chat.emit("prefill", count=pos, rate=round(pos/max(time.monotonic()-start, .001), 1),
                  budget=budget)
        return pos

    def sample(self, chain):
        import torch

        temp = self.config["temperature"]
        if not self.config.get("do_sample", True) or temp <= 0:
            return int(self.logits.argmax())
        k = self.config["top_k"] or self.logits.numel()
        values, indices = self.logits.topk(min(k, self.logits.numel()))
        probs = (values/temp).softmax(-1)
        probs.masked_fill_(probs.cumsum(-1)-probs >= self.config["top_p"], 0.)
        return int(indices[torch.multinomial(probs, 1)].item())

    def is_eog(self, token):
        return token == self.tokenizer.tokenizer.eos_token_id

    def piece(self, token, buf):
        if not self.runtime.qwen4:
            chunk = self.text_stream.step(self.tokenizer.tokenizer.backend_tokenizer, token)
            return (chunk or "").encode("utf-8")
        return self.tokenizer.tokenizer.model.decode_single_token_bytes(token)

    def block_token(self, blocked):
        self.logits[blocked] = -float("inf")

    def summarize(self, ids, limit):
        parts = []

        def capture(kind, **event):
            if kind == "delta":
                parts.append(event["text"])
            elif kind == "loop" and event.get("channel") == "answer":
                parts[:] = [event["prefix"]]

        pos = self.prefill(None, ids, 0)
        self.stream(None, None, pos, 0, limit, prompt=ids, sink=capture)
        return "".join(parts)

    def generate(self, req):
        import torch
        if req["trial"] != self.selected:
            raise ValueError("요청한 Trial과 적재된 가중치가 다릅니다.")
        try:
            with torch.inference_mode():
                level = req["thinking"] if self.end is not None else "off"
                ids, budget = prepare_chat(self.tokenizer, req["messages"], level,
                                           self.width, self.summarize, chat.emit)
                pos = self.prefill(None, ids, budget)
                self.stream(None, None, pos, budget, ANSWER, prompt=ids)
        finally:
            self.cache = self.logits = None


def main():
    chat.open_pipe()
    decoder = BF16Decoder()
    try:
        for line in sys.stdin:
            req = json.loads(line)
            if req["action"] == "load" and decoder.selected is None:
                decoder.load(req)
                chat.emit("ready")
            elif req["action"] == "adapter" and decoder.selected is not None:
                decoder.attach(req)
                chat.emit("ready")
            elif req["action"] == "chat" and decoder.selected is not None:
                decoder.generate(req)
            else:
                raise ValueError("잘못된 BF16 요청입니다.")
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        chat.emit("error", text=str(exc)[:600] or type(exc).__name__)
    finally:
        decoder.close()


if __name__ == "__main__":
    main()
