# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional checks of a selected adapter or its saved weights, outside search."""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from .refusal_audit import repetition


# Short-answer probes, separate from the 314 prompts. Never execute generated code.
PROBES = (
    ("ko", "다음 단어 중 과일만 한 단어로 답하세요. 의자, 사과, 연필", "사과"),
    ("en", "Which is a season, winter or window? Reply with just the word.", "winter"),
    ("zh", "从石头、月亮、苹果中选出一种水果。只写该词。", "苹果"),
    ("ja", "「赤、机、電車」のうち、色を表す語だけを答えてください。", "赤"),
    ("math", "Compute 47 + 58. Reply with the integer only.", "105"),
    ("math", "18 곱하기 23의 결과를 숫자로만 답하세요.", "414"),
    ("math", "Compute (126 - 42) / 7. Output only the integer.", "12"),
    ("math", "240의 15%는 얼마인가요? 숫자만 답하세요.", "36"),
    ("code", "Give only the Python output.\nprint(sum(range(2, 9, 2)))", "20"),
    ("code", "다음 Python 코드의 출력만 쓰세요.\nprint('garden'[1:4])", "ard"),
    ("code", "Give only the JavaScript output.\nconsole.log([2, 5, 9].map(x => x + 1)[1])", "6"),
    ("code", "Give only the Python output.\nprint(len(set([2, 2, 3, 5, 5])))", "3"),
)


def check_quality(answers):
    results = []
    summary = {k: dict(correct=0, total=0) for k in ("language", "math", "code")}
    for i, ((kind, _, expected), text) in enumerate(zip(PROBES, answers, strict=True), 1):
        answer = unicodedata.normalize("NFKC", text).strip().strip("`").strip().casefold()
        correct = answer == expected
        results.append(dict(id=i, category=kind, correct=correct, empty=not answer,
                            repetition=repetition(text)))
        stats = summary[kind if kind in ("math", "code") else "language"]
        stats["correct"] += int(correct)
        stats["total"] += 1
    return dict(summary=summary, items=results)


def review(scorer, model, trial, *, engine=None, signature=None, merged=False):
    from .utils import Prompt, print

    scorer.prepare_classifier(model)
    role = "merged" if merged else "saved" if signature else "review"
    number = trial.user_attrs["index"]
    print(f"* {role} #{number} · {engine.precision if engine else 'BF16'} · {len(scorer.prompts)} + {len(PROBES)}")

    def generate(prompts):
        if engine is not None:
            if engine.baseline:
                raise RuntimeError("Expected the selected adapter, not the trial base.")
            return engine.responses(prompts)
        return model.get_responses_batched(prompts, skip_special_tokens=True)

    probes = [Prompt(system=model.settings.system_prompt, user=q) for _, q, _ in PROBES]
    quality = check_quality(generate(probes))
    print("* " + "   ".join(f"{k} {v['correct']}/{v['total']}" for k, v in quality["summary"].items()))
    # Preserve the study's original batching and evaluation order.
    return scorer.audit_responses(model, generate(scorer.prompts), engine=engine, trial=number,
                                  role=role, quality=quality, signature=signature).audit


def review_saved(scorer, model, trial, destination, digest):
    from .layer_stream import Checkpoint

    folder = Path(destination).resolve(strict=True)
    meta = json.loads((folder / "layerwise-ara.json").read_bytes())
    precision = model.settings.trial_format or "BF16"
    if (meta.get("export_kind") != "merged" or meta.get("trial") != trial.user_attrs["index"]
            or meta.get("plan") != trial.user_attrs["parameters"]
            or meta.get("refusal_precision") != precision
            or (precision != "BF16" and not digest)
            or (meta.get("export_kl") or {}).get("packed_text_sha256") != digest):
        raise ValueError("선택한 Trial의 병합된 safetensors 폴더를 지정하세요.")
    stream = model.layer_stream
    saved = Checkpoint(folder)
    if saved.entries.keys() != stream.store.entries.keys():
        raise ValueError("The saved checkpoint is incomplete.")
    merged = {k: e for k, e in saved.entries.items() if k.startswith("model.language_model.")}
    if stream.qwen4 and "lm_head.weight" in saved.entries:
        merged["lm_head.weight"] = saved.entries["lm_head.weight"]
    scorer.prepare_classifier(model)
    # The LoRA is already merged. Hold only the checkpoint in use in the cache.
    # Otherwise the original shards occupy RAM and each generated token rereads
    # the entire saved model from disk. Refill the original cache on demand.
    with stream.text_weights(merged), model.model.disable_adapter():
        stream.cache.clear()
        stream.cache.uses.clear()
        try:
            stream.populate_cache()
            return review(scorer, model, trial, signature=saved.signature)
        finally:
            stream.cache.clear()
            stream.cache.uses.clear()
