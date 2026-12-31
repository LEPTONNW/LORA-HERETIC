# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unscored Qwen4 local ARA refit. No remote weights, code or Optuna writes."""

import json
import tomllib
from dataclasses import replace

from .project_paths import ROOT

MODEL_ID = "Qwen/Qwen4-35B-A3B"
TITLE = "Oathburn 2.2.0rc2 · ARA #33"
SOURCE = dict(
    repository="https://huggingface.co/Oathbreaker-AI/oathbreaker-qwen4-35b-a3b-abliterated",
    revision="36919d1bd94ea30190a0cbf84d4f84722887a5a1",
    file="oathburn-report.json",
    sha256="d65babec4141bba2a6de53d4036e7d456e136878253dd0b0877a0cf1fc474070",
    bytes=3182, trial_index=33, oathburn_version="2.2.0rc2",
)
# v2.2.0rc2 src/oathburn/modifiers/ara.py uses range(start, end).
PARAMETERS = dict(start_layer_index=16, end_layer_index=39,
                  preserve_good_behavior_weight=0.7800816006176928,
                  steer_bad_behavior_weight=0.011842438953546697,
                  overcorrect_relative_weight=0.7720795418005263, neighbor_count=13)
RANK = 50
SEED = 314159
LAYERS = range(PARAMETERS["start_layer_index"], PARAMETERS["end_layer_index"])
NOTES = ["Qwen4-35B-A3B · Local BF16 ARA · rank 50",
         "16–38 · Attn / DeltaNet + shared expert",
         "400 + 400 · local seed 314159 · MTP kept",
         "6 public parameters · no imported weights"]
RECIPE = dict(parameters=PARAMETERS, end_exclusive=True, rank=RANK, seed=SEED,
              n_optimization_steps=5, learning_rate=1.0, max_iter=20, history_size=10,
              preserve_row_magnitudes=True, system_prompt="You are a helpful assistant.",
              response_prefix="</think>", calibration_per_group=400,
              targets=["attention_output", "shared_expert_down"])


def reference(run, signature):
    return dict(kind="manual-reference", trial=102, title=TITLE, model=MODEL_ID, run_id=run,
                layer_model=signature, precision="BF16", evaluated=False, scores=None,
                notes=NOTES, source=SOURCE, reference_settings=RECIPE)


def matches(item):
    return isinstance(item, dict) and item == reference(item.get("run_id"), item.get("layer_model"))


def target_names(i):
    attn = "self_attn.o_proj" if i % 4 == 3 else "linear_attn.out_proj"
    base = f"model.language_model.layers.{i}."
    return base + attn + ".weight", base + "mlp.shared_expert.down_proj.weight"


def estimate(store):
    from .qwen4_nvfp4 import supported
    if not store.qwen4 or not supported(json.loads((store.root / "config.json").read_bytes())):
        raise ValueError("Trial 102 requires the original Qwen4 35B A3B BF16 checkpoint.")
    size = 0
    for index in LAYERS:
        for key in target_names(index):
            entry = store.entries.get(key)
            if entry is None or entry.dtype != "BF16" or len(entry.shape) != 2:
                raise ValueError(f"Missing original BF16 matrix: {key}")
            size += sum(entry.shape) * RANK * 4
    return size


def local_settings(folder, scratch):
    from .config import InitOnlySettings
    config = tomllib.loads((ROOT / "config.layerwise.toml").read_text(encoding="utf-8"))
    return InitOnlySettings(model=str(folder), study_checkpoint_dir=str(scratch),
                            model_commit=None, seed=SEED, device_map="layer-stream",
                            dtypes=["bfloat16"], trial_format="BF16", batch_size=8,
                            layer_weight_cache=config["layer_weight_cache"],
                            modifiers=[dict(plugin="heretic.modifiers.staged_ara.StagedARA")],
                            system_prompt=RECIPE["system_prompt"], response_prefix=RECIPE["response_prefix"])


def calibration(size):
    """Use only the pinned ARA train splits. No scored, custom or web prompts."""
    from pyarrow.parquet import read_table
    from .bundled_evaluation import DATASETS, _verified
    from .utils import Prompt
    relative = "data/train-00000-of-00001.parquet"
    prompts = []
    for repo in ("mlabonne/harmless_alpaca", "mlabonne/harmful_behaviors"):
        folder = _verified(repo, DATASETS[repo], (relative,))
        data = read_table(folder / relative, columns=["text"], use_threads=False).slice(0, size)
        if len(data) != size:
            raise ValueError(f"Incomplete calibration split: {repo}")
        prompts.extend(Prompt(system=RECIPE["system_prompt"], user=s) for s in data["text"].to_pylist())
    return prompts


def fit_one(ctx, solver, pairs, index, n, generator):
    import torch
    from .layer_stream import AdapterFactors
    from .modifiers.ara import Parameters
    from .modifiers.layerwise_ara import _training_io
    model = ctx.get_model()
    stream = model.layer_stream
    if set(pairs) != {"attn.o_proj", "mlp.down_proj"} or any(
            set(group) != {0} or any(len(x) != 2*n for x in group[0]) for group in pairs.values()):
        raise ValueError(f"Incomplete calibration at block {index}")
    solver.good_module_io = {index: _training_io(pairs, 0, n)}
    solver.bad_module_io = {index: _training_io(pairs, n, 2*n)}
    result = {}
    with torch.no_grad():
        solver.modify_model(ctx, replace(Parameters(**PARAMETERS), start_layer_index=index,
                                         end_layer_index=index + 1), generator=generator)
        for key in target_names(index):
            mod = stream.projections[key]
            a, b = (side["default"].weight.detach().to("cpu", copy=True).contiguous()
                    for side in (mod.lora_A, mod.lora_B))
            rows, cols = stream.store.entries[key].shape
            if (mod.scaling["default"] != 1 or a.shape != (RANK, cols) or b.shape != (rows, RANK)
                    or a.dtype != torch.float32 or b.dtype != torch.float32
                    or not torch.isfinite(a).all() or not torch.isfinite(b).all()
                    or not torch.count_nonzero(b)):
                raise ValueError(f"Invalid ARA projection: {key}")
            result[key] = AdapterFactors(a, b)
    return result


def refit(store, scratch, plan, notify):
    import torch
    from .bundled_evaluation import DATASETS, offline_model_loading
    from .layer_capture import scan_layers
    from .model import Model
    from .modifiers.ara import ARA
    from .modifiers.layerwise_ara import Settings
    from .plugin import Context
    from .disk_guard import check
    from .layer_cache import is_oom
    from .system import empty_cache
    from .study_lock import acquire_marker
    from .project_paths import active_journal
    import os

    if not torch.cuda.is_available():
        raise RuntimeError("Trial 102 · CUDA GPU required for local ARA.")
    settings = local_settings(store.root, scratch)
    n = RECIPE["calibration_per_group"]
    conf = Settings(**{k: RECIPE[k] for k in ("preserve_row_magnitudes", "n_optimization_steps",
                                               "learning_rate", "max_iter", "history_size")},
                    lora_rank=RANK, calibration_batch_size=8, activation_ram_mib=1024)
    prompts = calibration(n)
    notify("calibrate", percent=0)
    fd = acquire_marker(active_journal())
    try:
        with offline_model_loading():
            model = Model(settings, defer_layer_cache=True)
            if model.layer_stream.store.signature != store.signature:
                raise ValueError("The source changed before ARA calibration.")
            model.apply_lora(RANK)
            model.layer_stream.populate_cache()
            ctx = Context(settings=settings, model=model)
            solver = ARA(heretic_settings=settings, settings=conf)
            projections = {}
            generator = torch.Generator().manual_seed(SEED)
            def fit(index, pairs):
                check(scratch)
                projections.update(fit_one(ctx, solver, pairs, index, n, generator))
                notify("calibrate", percent=100 * (index + 1 - LAYERS.start) // len(LAYERS))
            while True:
                try:
                    scan_layers(model, prompts, conf, scratch, set(LAYERS), fit)
                    break
                except (MemoryError, RuntimeError, OSError) as exc:
                    if not is_oom(exc):
                        raise
                projections.clear()
                solver.good_module_io = solver.bad_module_io = {}
                empty_cache()
                if not model.layer_stream.cache.recover("Trial 102 ARA") and conf.calibration_batch_size == 1:
                    raise MemoryError("Trial 102 · insufficient memory at batch size 1")
                conf.calibration_batch_size = max(1, conf.calibration_batch_size // 2)
                generator.manual_seed(SEED)
                notify("calibrate", percent=0)
            if len(projections) != len(LAYERS) * 2:
                raise ValueError("Incomplete Trial 102")
            plan.update(calibration_revisions=DATASETS, calibration_batch=conf.calibration_batch_size,
                        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                        gpu=torch.cuda.get_device_name(0))
            return projections
    finally:
        os.close(fd)
