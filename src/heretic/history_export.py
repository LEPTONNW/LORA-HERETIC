# SPDX-License-Identifier: AGPL-3.0-or-later
"""Export a completed Trial or an explicitly selected, unscored reference."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from .disk_guard import FLOOR, check, watch
from .project_paths import MODEL, OUTPUT, active_journal, checkpoint_model
from .tui_status import model_label


def selected_trial(path, number, run, signature, precision, *, reference_sha256=None):
    # A retried Trial can have the same display number as a failed Optuna entry.
    # Only a COMPLETE journal record with that number may supply the plan.
    study, trials, completed = {}, {}, set()
    with path.open("rb") as journal:
        for line in journal:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            op = row["op_code"]
            if op == 2:
                study.update(row["user_attr"])
            elif op == 8:
                trials.setdefault(row["trial_id"], {}).update(row["user_attr"])
            elif op == 6 and row.get("state") == 1 and row.get("datetime_complete"):
                completed.add(row["trial_id"])
    settings = json.loads(study["settings"])
    fmt = settings.get("trial_format") or (
        "NVFP4" if settings.get("trial_nvfp4") else "Q4_K_M" if settings.get("trial_q4") else "BF16"
    )
    if (not signature or study.get("layer_model") != signature or fmt != precision
            or (settings.get("layer_run_id") or "") != run):
        raise ValueError("탐색 기록이 변경됐습니다. Trial을 다시 선택하세요.")
    checkpoint_model(settings["model"], MODEL, path, signature)
    matches = [attrs for i, attrs in trials.items()
               if i in completed and attrs.get("index", i + 1) == number]
    if reference_sha256 is not None:
        from .reference_export import selection

        if (precision != "BF16" or not run or not study.get("finished")
                or any(attrs.get("index", i + 1) == number for i, attrs in trials.items())):
            raise ValueError("참고 Trial 번호나 탐색 상태가 변경되었습니다.")
        plan = selection(path, number, run, signature, reference_sha256)
        rank = plan["reference_settings"]["rank"]
        return dict(parameters=plan, scores=None), settings["max_shard_size"], rank, None
    if len(matches) != 1 or not matches[0].get("scores"):
        raise ValueError(f"완료된 Trial #{number}을 확인할 수 없습니다.")
    trial = matches[0]
    plan = trial["parameters"]
    key = "StagedARA" if "stage" in plan else "LayerwiseARA"
    options = settings["modifier"][key]
    if not plan.get("bank_id") or plan["bank_id"] != options["bank_id"]:
        raise ValueError("Trial과 레이어 후보 기록이 일치하지 않습니다.")
    digest = study.get("trial_base_sha256")
    if precision != "BF16" and not digest:
        raise ValueError("양자화된 Trial의 베이스 해시가 없습니다.")
    return trial, settings["max_shard_size"], options["lora_rank"], digest


def factors(store, journal_dir, run, plan, rank):
    import torch
    from .layer_stream import AdapterFactors
    from .trial_chat import adapter_pairs

    config = json.loads((store.root / "config.json").read_bytes())
    if len(plan["layers"]) != (config.get("text_config") or config)["num_hidden_layers"]:
        raise ValueError("Trial과 원본 모델의 층 수가 다릅니다.")
    result = {}
    pairs = adapter_pairs(store, None, run or plan["bank_id"], plan, journal_dir=journal_dir)
    for name, a, b, shape, scale in pairs:
        if (len(shape) != 2 or a.shape != (rank, shape[1]) or b.shape != (shape[0], rank)
                or a.dtype != torch.float32 or b.dtype != torch.float32 or scale != 1
                or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
            raise ValueError(f"Invalid LoRA factors: {name}")
        if torch.count_nonzero(b).item():
            result[name] = AdapterFactors(a.contiguous(), b.contiguous())
    if not result:
        raise ValueError("선택한 Trial에 적용할 어댑터가 없습니다.")
    return result


def save_adapter(folder, store, projections, rank):
    from peft import LoraConfig
    from safetensors.torch import save_file, safe_open
    import torch

    tensors, targets = {}, []
    for key, pair in projections.items():
        module = key.removesuffix(".weight")
        targets.append(module)
        for side, value in (("A", pair.a), ("B", pair.b)):
            tensors[f"base_model.model.{module}.lora_{side}.weight"] = value
    config = LoraConfig(base_model_name_or_path=str(store.root), task_type="CAUSAL_LM",
                        inference_mode=True, target_modules=targets, r=rank, lora_alpha=rank,
                        lora_dropout=0, bias="none")
    config.save_pretrained(folder)
    path = folder / "adapter_model.safetensors"
    save_file(tensors, path, metadata={"format": "pt"})
    with safe_open(path, framework="pt", device="cpu") as saved:
        if (set(saved.keys()) != tensors.keys()
                or not all(torch.equal(saved.get_tensor(k), v) for k, v in tensors.items())):
            raise IOError("저장한 LoRA와 Trial의 가중치가 일치하지 않습니다.")


def save_merged(folder, store, projections, limit, precision, digest, number, notify):
    from .layer_stream import Checkpoint

    last = 0.0

    def writing(done, total, phase="weights"):
        nonlocal last
        now = time.monotonic()
        if now - last > 0.3 or done == total:
            check()
            notify(phase, percent=min(100, int(done * 100 / total)))
            last = now

    with ExitStack() as stack:
        entries = None
        if precision != "BF16":
            if store.qwen4:
                raise ValueError("Qwen4 MoE Trial은 BF16만 지원합니다.")
            from .trial_engine import _scratch
            from .trial_gguf import quantizer, write_base
            from .trial_pair import export_pair, trial_entries

            notify("base")
            gg = quantizer()
            stream = SimpleNamespace(store=store, layers=range(60), cache=SimpleNamespace(safe_mode=True))
            file = stack.enter_context(_scratch("history-base"))
            packed = write_base(stream, gg, file, precision, progress=lambda n, m: writing(n, m, "base"))
            base = None, file, packed
            entries = trial_entries(store, base, precision, digest, folder, gg=gg)
        notify("weights", percent=0)
        store.export(folder, limit, projections, precision=precision, text_entries=entries, progress=writing)
        for name in ("tokenizer.json", "tokenizer_config.json", "tiktoken.model", "tokenizer.model",
                     "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
                     "LICENSE", "NOTICE"):
            source = store.root / name
            if source.is_file():
                shutil.copyfile(source, folder / name)
        notify("verify")
        saved = Checkpoint(folder)
        if (store.entries.keys() != saved.entries.keys()
                or any((entry.dtype, entry.shape) != (saved.entries[key].dtype, saved.entries[key].shape)
                       for key, entry in store.entries.items())):
            raise IOError("병합본의 가중치 구성이 원본과 다릅니다.")
        if entries is not None:
            notify("pair")
            return export_pair(saved, number, base, set(projections), gg=gg,
                               progress=lambda n, m: writing(n, m, "pair"))
    return None


def publish(folder, name):
    # Windows rename refuses an existing destination, including concurrent exports.
    for n in range(1, 10000):
        dest = folder.parent / (name if n == 1 else f"{name}-{n}")
        try:
            if not dest.exists():
                return folder.rename(dest)
        except FileExistsError:
            continue
    raise FileExistsError(name)


def export(number, run, signature, precision, kind, notify, *, reference_sha256=None):
    from .layer_stream import Checkpoint

    if kind not in ("adapter", "merged") or number < 1:
        raise ValueError("Invalid Trial selection")
    journal = active_journal()
    trial, limit, rank, digest = selected_trial(journal, number, run, signature, precision,
                                               reference_sha256=reference_sha256)
    store = Checkpoint(MODEL)
    if store.signature != signature:
        raise ValueError("현재 models의 원본 가중치가 선택한 Trial과 다릅니다.")
    plan = trial["parameters"]
    refit = reference_sha256 is not None and plan["kind"] == "local_ara_refit"
    if reference_sha256 is not None and not refit and kind != "merged":
        raise ValueError("참고 Trial은 전체 BF16 병합본으로 저장하세요.")
    if refit:
        from . import oathburn_recipe
        adapter_size = oathburn_recipe.estimate(store)
    if reference_sha256 is None:
        notify("bank")
        projections = factors(store, journal.parent, run, plan, rank)
    OUTPUT.mkdir(exist_ok=True)
    if OUTPUT.resolve().is_relative_to(store.root):
        raise ValueError("output 경로가 원본 모델 폴더 안에 있습니다.")
    check(OUTPUT)
    size = (sum(e.length for e in store.entries.values()) if kind == "merged" else
            adapter_size if refit else
            sum(p.a.nbytes + p.b.nbytes for p in projections.values()))
    required = size + FLOOR + 64 * 1024**2
    if reference_sha256 is not None and not refit:
        required += plan["source"]["bytes"]
    free = shutil.disk_usage(OUTPUT).free
    if free < required:
        raise OSError(f"저장 공간 부족 · 최소 {required / 2**30:.2f} GiB 필요 · {free / 2**30:.2f} GiB 남음")
    if reference_sha256 is not None:
        from . import reference_export

        if refit:
            projections = oathburn_recipe.refit(store, journal.parent / "references", plan, notify)
        else:
            projections = reference_export.factors(store, journal.parent / "references", notify)
        plan["edited_tensors"] = sorted(projections)
    label = re.sub(r"[^\w.-]+", "-", model_label(MODEL)).strip("-.") or "Model"
    suffix = "LoRA" if kind == "adapter" else "Merged"
    name = f"{label}-Heretic-Trial-{number:03d}-{precision}-{suffix}"
    # Only our private, unpublished scratch files live in the temporary directory.
    with tempfile.TemporaryDirectory(dir=OUTPUT, prefix=".trial-", suffix=".partial") as tmp:
        folder = Path(tmp)
        pair = None
        if kind == "adapter":
            notify("adapter")
            save_adapter(folder, store, projections, rank)
        else:
            pair = save_merged(folder, store, projections, limit, precision, digest, number, notify)
        meta = dict(trial=number, run_id=run, layer_model=signature, refusal_precision=precision,
                    export_kind=kind, plan=plan, scores=trial["scores"],
                    export_kl=dict(packed_text_sha256=digest, merged_gguf=pair) if pair else None,
                    saved_kl_measured=False)
        if reference_sha256 is not None:
            # The original study and the selected recipe must still agree at publication.
            selected_trial(active_journal(), number, run, signature, precision,
                           reference_sha256=reference_sha256)
            meta.update(evaluated=False, origin="manual-reference")
        with (folder / "layerwise-ara.json").open("x", encoding="utf8") as file:
            json.dump(meta, file, ensure_ascii=False, indent=2, allow_nan=False)
        check()
        if Checkpoint(MODEL).signature != signature:
            raise ValueError("저장 중 원본 모델 파일이 변경됐습니다.")
        return publish(folder, name)


def main():
    from .qwen4_runtime import activate
    activate()
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--signature", required=True)
    parser.add_argument("--precision", choices=("BF16", "Q4_K_M", "Q6_K", "Q8_0", "NVFP4"), required=True)
    parser.add_argument("--kind", choices=("adapter", "merged"), required=True)
    parser.add_argument("--reference-sha256")
    args = parser.parse_args()

    def notify(event, **payload):
        print(json.dumps(dict(event=event, **payload)), flush=True)

    try:
        with watch(lambda drive: notify("error", message=f"{drive} 디스크 공간 부족")):
            notify("check")
            import torch
            torch.set_num_threads(min(4, torch.get_num_threads()))
            dest = export(args.trial, args.run, args.signature, args.precision, args.kind, notify,
                          reference_sha256=args.reference_sha256)
            notify("done", folder=dest.name)
    except Exception as exc:
        notify("error", message=f"{type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
