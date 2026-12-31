# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import sys

from .qwen4_runtime import activate as activate_qwen4, require_bf16

activate_qwen4()

# Use the native allocator without CUDA virtual-memory expansion on Windows.
# A mapping failure during batch probing can leave expandable segments unusable.
if (
    "PYTORCH_ALLOC_CONF" not in os.environ
    and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
):
    os.environ["PYTORCH_ALLOC_CONF"] = (
        "backend:native,expandable_segments:False"
        if os.name == "nt"
        else "expandable_segments:True"
    )

# Silence warning spam from PyTorch's C++ logging.
if "TORCH_CPP_LOG_LEVEL" not in os.environ:
    os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"

# Ensure standard output/error use UTF-8 instead of system default charmap (e.g. cp1252 on Windows).
for stream in (sys.stdout, sys.stderr):
    if (
        hasattr(stream, "reconfigure")
        and (getattr(stream, "encoding", "") or "").lower() != "utf-8"
    ):
        stream.reconfigure(encoding="utf-8")  # type: ignore


if os.name == "nt" and os.environ.get("HERETIC_DEVICE_MAP") == "layer-stream":
    os.environ.setdefault("HERETIC_AUTO_CUDA", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
if os.environ.get("HERETIC_AUTO_CUDA") == "1" and not {"-h", "--help"}.intersection(sys.argv[1:]):
    from .trial_runtime import ensure_torch

    ensure_torch()

from .bundled_evaluation import offline_model_loading
from .config import Settings
from .project_paths import (
    OUTPUT, STAGED, active_journal, checkpoint_model, export_directory_in_use, journal_path, old_filename,
    project_study, study_settings,
)


def _is_help_invocation() -> bool:
    args = sys.argv[1:]
    return "-h" in args or "--help" in args


# Parse and handle CLI help before importing heavyweight ML/runtime dependencies.
if _is_help_invocation():
    Settings()


# FIXME: Rich progress bars are currently disabled because of rendering issues
#        when used from multiple threads in parallel (e.g. by huggingface_hub).
"""
from .progress import patch_tqdm

# This patches tqdm class definitions, which must happen
# before any other module imports tqdm.
patch_tqdm()
"""

import json
import logging
import math
import random
import re
import time
import warnings
from contextlib import ExitStack, nullcontext
from importlib.metadata import version
from os.path import commonprefix
from pathlib import Path
from typing import Any, cast

import huggingface_hub
import lm_eval
import numpy as np
import optuna
import torch
import transformers
from huggingface_hub import HfApi, ModelCard, ModelCardData
from lm_eval.models.huggingface import HFLM
from optuna import Trial, TrialPruned
from optuna.exceptions import ExperimentalWarning
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import FrozenTrial, TrialState, create_trial
from pydantic import ValidationError
from questionary import Choice, Style
from rich.markup import escape
from rich.table import Table
from rich.text import Text
from rich.traceback import install

from .config import (
    DatasetSpecification,
    ExportStrategy,
    QuantizationMethod,
)
from .evaluator import Evaluator
from .model import Model, get_model_class
from .modifier import load_and_init_modifiers
from .plugin import Context, is_builtin_plugin
from .qwen4_adapters import trial_adapters
from .reproduce import (
    check_environment,
    collect_reproducibles,
    load_reproduction_information,
)
from .system import empty_cache, get_accelerator_info
from .tui_bridge import prompts as questionary, send
from .utils import (
    ask_if_unset,
    format_dataset_specification,
    format_duration,
    format_exception,
    get_file_sha256,
    get_readme_intro,
    is_dataset_specification_reproducible,
    is_hf_path,
    load_prompts,
    print,
    print_memory_usage,
    upload_reproduce_folder,
)


def obtain_export_strategy(
    settings: Settings,
    model: Model,
) -> ExportStrategy | None:
    """
    Gets the export strategy from settings or prompts the user.
    Provides info to the user if the model is quantized on memory use.
    Returns an export strategy, or None if cancelled.
    """

    if (
        settings.quantization == QuantizationMethod.BNB_4BIT
        and settings.export_strategy is None
    ):
        print()
        print(
            "The model was loaded with quantization. Merging requires reloading the base model."
        )
        print(
            "[yellow]WARNING: CPU merging requires dequantizing the entire model to system RAM.[/]"
        )
        print("[yellow]This can lead to system freezes if you run out of memory.[/]")

        try:
            # Estimate memory requirements by loading the model structure on the "meta" device.
            # This doesn't consume actual RAM but allows us to inspect the parameter count/dtype.
            #
            # Suppress warnings during meta device loading (e.g., "Some weights were not initialized").
            # These are expected and harmless since we're only inspecting model structure, not running inference.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                meta_model = get_model_class(settings.model).from_pretrained(
                    settings.model,
                    device_map="meta",
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True
                    if settings.model in model.trusted_models
                    else None,
                    **model.revision_kwargs,
                )
                footprint_bytes = meta_model.get_memory_footprint()
                footprint_gb = footprint_bytes / (1024**3)
                print(
                    f"[yellow]Estimated RAM required (excluding overhead): [bold]~{footprint_gb:.2f} GB[/][/]"
                )
        except Exception:
            # Fallback if meta loading fails (e.g. owing to custom model code
            # or bitsandbytes quantization config issues on the meta device).
            print(
                "[yellow]Rule of thumb: You need approximately 3x the parameter count in GB RAM.[/]"
            )
            print(
                "[yellow]Example: A 27B model requires ~80GB RAM. A 70B model requires ~200GB RAM.[/]"
            )

        print()

    return ask_if_unset(
        settings.export_strategy,
        questionary.select(
            "How do you want to export the model?",
            choices=[
                Choice(
                    title="Merge the LoRA and export the full model"
                    + (f" ({settings.trial_format or 'BF16'} → BF16 safetensors)"
                       if model.layer_stream is not None else "")
                    + (
                        ""
                        if settings.quantization == QuantizationMethod.NONE
                        else " (requires sufficient RAM)"
                    ),
                    value=ExportStrategy.MERGE,
                ),
                Choice(
                    title="Export the LoRA only (can be merged later)",
                    value=ExportStrategy.ADAPTER,
                ),
            ],
            style=Style([("highlighted", "reverse")]),
        ),
    )


def _batch_test_prompts(settings):
    print()
    spec = settings.batch_size_test_prompts
    print(f"Loading batch size test prompts from [bold]{format_dataset_specification(spec)}[/]...")
    prompts = load_prompts(settings, spec)
    print(f"* [bold]{len(prompts)}[/] prompts loaded")
    return prompts


def run():
    # Keep the study lock through the results menu. All temporary file
    # handles close on exit, including cancellation during batch selection.
    with ExitStack() as leases, ExitStack() as trial_files:
        _run(trial_files, leases)


def _run(trial_files: ExitStack, leases: ExitStack):
    # Modified "Pagga" font from https://budavariam.github.io/asciiart-text/
    print(
        "[#ffd700]█░░░█▀█░█▀▄░▄▀▄[/]  [cyan]█░█░█▀▀░█▀▄░█▀▀░▀█▀░█░█▀▀[/]  "
        f"[strike]v{version('heretic-llm')}[/]  [bold #ffd700]v1.0[/]"
    )
    print(
        "[#ffd700]█░░░█░█░█▀▄░█▀█[/]  [cyan]█▀█░█▀▀░█▀▄░█▀▀░░█░░█░█░░[/]  "
        "[blue underline]https://heretic-project.org[/]"
    )
    print(
        "[#ffd700]▀▀▀░▀▀▀░▀░▀░▀░▀[/]  [cyan]▀░▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀▀▀[/]  "
        "[blue underline]https://github.com/p-e-w/heretic[/]"
    )
    print()

    if (
        # There is at least one argument (argv[0] is the program name).
        len(sys.argv) > 1
        # Heretic is being invoked in standard (model processing) mode.
        and "--collect-reproducibles" not in sys.argv
        and "--reproduce" not in sys.argv
        # No model has been explicitly provided.
        and "--model" not in sys.argv
        # The last argument is a parameter value rather than a flag (such as "--help").
        and not sys.argv[-1].startswith("-")
    ):
        # Assume the last argument is the model.
        sys.argv.insert(-1, "--model")

    # Work around the "model" argument being required
    # when Heretic is invoked in a non-processing mode.
    if (
        "--collect-reproducibles" in sys.argv or "--reproduce" in sys.argv
    ) and "--model" not in sys.argv:
        sys.argv.extend(["--model", ""])

    try:
        # The required argument "model" must be provided by the user,
        # either on the command line or in the configuration file.
        settings = Settings()
    except ValidationError as error:
        print(f"[red]Configuration contains [bold]{error.error_count()}[/] errors:[/]")

        for error_details in error.errors():
            print(
                f"[bold]{error_details['loc'][0]}[/]: [yellow]{error_details['msg']}[/]"
            )

        print()
        print(
            "Run [bold]heretic --help[/] or see [bold]config.default.toml[/] for details about configuration parameters."
        )
        return

    if settings.collect_reproducibles is not None:
        collect_reproducibles(settings.collect_reproducibles)
        return

    reproduction_mode = settings.reproduce is not None

    if settings.reproduce is not None:
        print(f"Loading reproduction information from [bold]{settings.reproduce}[/]...")
        # FIXME: "Reproduction"/"reproducibility" name inconsistency!
        reproduction_information = load_reproduction_information(settings.reproduce)

        if reproduction_information["version"] != "4":
            print(
                f"[red]Unsupported file format version: [bold]{reproduction_information['version']}[/].[/] "
                "This version of Heretic reads version 4 (plugin-based) reproduce.json files. "
                "Older files were produced before the introduction of the plugin system and are not supported. "
                "Please install Heretic 1.4 to use these files."
            )
            return

        if not check_environment(settings, reproduction_information):
            return

        print()

        settings = Settings.model_validate_init_only(
            reproduction_information["settings"], settings
        )

    if settings.seed is None:
        settings.seed = random.randint(0, 2**32 - 1)

    transformers.set_seed(settings.seed)

    print(get_accelerator_info())

    if settings.print_debug_information:
        print()
        print(torch.__config__.show().strip())
        print()
        print(
            f"torch.backends.mkldnn.enabled = [bold]{torch.backends.mkldnn.enabled}[/]"
        )
        print(f"torch.get_num_threads() = [bold]{torch.get_num_threads()}[/]")
        print(
            f"torch.get_num_interop_threads() = [bold]{torch.get_num_interop_threads()}[/]"
        )

    # We don't need gradients as we only do inference.
    torch.set_grad_enabled(False)

    # While determining the optimal batch size, we will try many different batch sizes,
    # resulting in many computation graphs being compiled. Raising the limit (default = 8)
    # avoids errors from TorchDynamo assuming that something is wrong because we
    # recompile too often.
    torch._dynamo.config.cache_size_limit = 64

    # Silence warning spam from Transformers.
    # In my entire career I've never seen a useful warning from that library.
    transformers.logging.set_verbosity_error()

    # Another library that generates warning spam.
    logging.getLogger("lm_eval").setLevel(logging.ERROR)

    # We do our own trial logging, so we don't need the INFO messages
    # about parameters and results.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Silence the warning about multivariate TPE being experimental.
    warnings.filterwarnings("ignore", category=ExperimentalWarning)

    os.makedirs(settings.study_checkpoint_dir, exist_ok=True)

    layerwise_job = (
        settings.device_map == "layer-stream"
        and settings.evaluate_model is None and not reproduction_mode
    )
    portable = layerwise_job and project_study(settings.study_checkpoint_dir, settings.model)
    if (portable and settings.checkpoint_action == "continue"
            and Path(settings.study_checkpoint_dir).absolute() == STAGED):
        settings.study_checkpoint_dir = str(active_journal().parent)
    study_checkpoint_file = (
        str(journal_path(settings.study_checkpoint_dir, settings.model))
        if portable else os.path.join(settings.study_checkpoint_dir, old_filename(settings.model))
    )
    if layerwise_job:
        from .trial_choice import choose_format, recycle_previous, study_lease
        from .custom_prompts import bind_study, evaluation_items
        from .trial_runtime import check_trial

        leases.enter_context(study_lease(study_checkpoint_file))
        if settings.checkpoint_action == "continue" and not Path(study_checkpoint_file).is_file():
            raise ValueError("이어갈 레이어 탐색 기록이 없습니다. Start로 새 탐색을 시작하세요.")

    from .disk_guard import journal
    journal(study_checkpoint_file)
    lock_obj = JournalFileOpenLock(study_checkpoint_file)
    backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
    storage = JournalStorage(backend)

    try:
        existing_study = storage.get_all_studies()[0]
    except IndexError:
        existing_study = None

    if (
        existing_study is not None
        and settings.evaluate_model is None
        and not reproduction_mode
    ):
        restored = Settings.model_validate_init_only(
            json.loads(existing_study.user_attrs["settings"]), settings
        )
        if (restored.device_map == "layer-stream") != layerwise_job:
            raise ValueError("The selected checkpoint belongs to a different loading mode.")
        if layerwise_job:
            expected = existing_study.user_attrs.get("layer_model")
            original = restored.model
            restored.model = checkpoint_model(original, settings.model, study_checkpoint_file, expected)
            if portable and expected and Path(original) != Path(settings.model):
                # Validate before a restart could recycle any files. The model
                # loader also checks again when it opens the actual study.
                from .layer_stream import Checkpoint

                if Checkpoint(Path(restored.model)).signature != expected:
                    raise ValueError("이동한 체크포인트와 현재 models의 원본 가중치 정보가 다릅니다.")
            print(f"* 저장된 평가 형식 [bold]{restored.trial_format or 'BF16'}[/]")
        choices = []

        if existing_study.user_attrs.get("finished", False):
            if settings.checkpoint_action is None:
                print()
                print(
                    "[green]You have already processed this model.[/] "
                    "You can show the results from the previous run, allowing you to export models or to run additional trials. "
                    "Alternatively, you can ignore the previous run and start from scratch. "
                    "This will delete the checkpoint file and all results from the previous run."
                )

            choices.append(
                Choice(
                    title="Show the results from the previous run",
                    value="continue",
                )
            )
        else:
            if settings.checkpoint_action is None:
                print()
                print(
                    "[yellow]You have already processed this model, but the run was interrupted.[/] "
                    "You can continue the previous run from where it stopped. This will override any specified settings. "
                    "Alternatively, you can ignore the previous run and start from scratch. "
                    "This will delete the checkpoint file and all results from the previous run."
                )

            choices.append(
                Choice(
                    title="Continue the previous run",
                    value="continue",
                )
            )

        choices.append(
            Choice(
                title="Ignore the previous run and start from scratch",
                value="restart",
            )
        )

        choices.append(
            Choice(
                title="Exit program",
                value="",
            )
        )

        if settings.checkpoint_action is None:
            print()

        action = ask_if_unset(
            settings.checkpoint_action,
            questionary.select(
                "How would you like to proceed?",
                choices=choices,
                style=Style([("highlighted", "reverse")]),
            ),
        )

        if action is None or action == "":
            return

        if action == "continue":
            settings = restored
            if layerwise_job:
                evaluation_items(settings.custom_refusal_revision)
                check_trial(settings.trial_format)
            if layerwise_job and settings.seed is not None:
                transformers.set_seed(settings.seed)
        elif action == "restart":
            if layerwise_job:
                if not choose_format(settings, restored):
                    return
                bind_study(settings)
                check_trial(settings.trial_format)
                next_file = Path(study_checkpoint_file)
                if portable and next_file.name != "models.jsonl":
                    # Reserve the portable name before recycling a legacy study.
                    next_file = next_file.with_name("models.jsonl")
                    leases.enter_context(study_lease(str(next_file)))
                recycle_previous(study_checkpoint_file, restored)
                study_checkpoint_file = str(next_file)
                journal(study_checkpoint_file)
                lock_obj = JournalFileOpenLock(study_checkpoint_file)
            else:
                os.unlink(study_checkpoint_file)
            backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
            storage = JournalStorage(backend)
            existing_study = None
        else:
            raise ValueError(f"Unknown checkpoint action: {action}")
    elif layerwise_job:
        if settings.checkpoint_action == "continue":
            raise ValueError("이어갈 레이어 탐색 기록이 없습니다. Start로 새 탐색을 시작하세요.")
        if not choose_format(settings, None):
            return
        bind_study(settings)
        check_trial(settings.trial_format)

    if layerwise_job:
        require_bf16(settings)
    trial_format = settings.trial_format if layerwise_job else None
    use_quantized = trial_format not in (None, "BF16")
    if layerwise_job and settings.batch_size == 0:
        settings.batch_size = 8

    def open_study(directions):
        return optuna.create_study(
            sampler=TPESampler(
                n_startup_trials=settings.n_startup_trials,
                n_ei_candidates=128,
                multivariate=True,
                # Stage 3 has its own dense subspace. Trials in the other
                # stages do not suggest continuous ARA hyperparameters.
                group=layerwise_job and settings.modifiers[0].plugin == "heretic.modifiers.staged_ara.StagedARA",
                seed=settings.seed,
            ),
            storage=storage,
            directions=directions,
            study_name="heretic",
            load_if_exists=True,
        )

    study = None
    if layerwise_job:
        # The first conversion and batch search can themselves be interrupted.
        study = open_study([c.optimization for c in settings.scorers if c.optimization != "none"])
        if existing_study is None:
            study.set_user_attr("settings", study_settings(settings, portable))
            study.set_user_attr("finished", False)
        print(f"* 이번 탐색의 평가 및 병합 기준 [bold]{trial_format or 'BF16'}[/]")

    quant_setup = use_quantized and (settings.trial_batch_size == 0 or settings.response_prefix is None)
    local_model = layerwise_job and Path(settings.model).is_dir()
    if local_model:
        print("* Local layerwise model · HF Hub offline during loading")
    with offline_model_loading() if local_model else nullcontext():
        model = Model(settings, defer_layer_cache=quant_setup)
    if (model.layer_stream is not None and existing_study is not None
            and not reproduction_mode and settings.evaluate_model is None):
        expected = existing_study.user_attrs.get("layer_model")
        if expected and expected != model.layer_stream.store.signature:
            raise ValueError("This layerwise study belongs to different model shards.")
        model.layer_stream.baseline_scores = dict(existing_study.user_attrs.get("layer_baselines", {}))
    if layerwise_job:
        study.set_user_attr("layer_model", model.layer_stream.store.signature)
    print()
    print_memory_usage()

    trial_base = None
    setup_engine = None
    if quant_setup:
        from .trial_engine import temporary_base, trial_session

        trial_base = trial_files.enter_context(temporary_base(model, study))
        setup_gpu = trial_files.enter_context(ExitStack())
        setup_engine = setup_gpu.enter_context(trial_session(model, trial_base, setup=True))
        if settings.trial_batch_size == 0:
            batch_size_test_prompts = _batch_test_prompts(settings)
            print(f"Determining optimal {trial_format} batch size...")
            settings.trial_batch_size = setup_engine.choose_batch_size(batch_size_test_prompts)
            study.set_user_attr("settings", study_settings(settings, portable))
    if use_quantized:
        print(f"* {trial_format} batch size: [bold]{settings.trial_batch_size}[/] / BF16 batch size: [bold]{settings.batch_size}[/]")

    if settings.batch_size == 0:
        batch_size_test_prompts = _batch_test_prompts(settings)

        print()
        print("Determining optimal batch size...")

        batch_size = 1
        best_batch_size = -1
        best_performance = -1

        while batch_size <= settings.max_batch_size:
            print(f"* Trying batch size [bold]{batch_size}[/]... ", end="")

            prompts = batch_size_test_prompts * math.ceil(
                batch_size / len(batch_size_test_prompts)
            )
            prompts = prompts[:batch_size]

            try:
                # Streaming reads a full decoder on each token. Warm up the
                # prefill once, then time the same full responses as usual.
                if model.layer_stream is not None:
                    model.generate(prompts, max_new_tokens=1)
                else:
                    model.get_responses(prompts)

                start_time = time.perf_counter()
                responses = model.get_responses(prompts)
                end_time = time.perf_counter()
            except Exception as error:
                if model.layer_stream is not None and not isinstance(error, torch.cuda.OutOfMemoryError):
                    raise
                if batch_size == 1:
                    # Even a batch size of 1 already fails.
                    # We cannot recover from this.
                    raise

                formatted = format_exception(error)
                if "\n" in formatted:
                    print(f"[red]Failed:\n{formatted}[/]")
                else:
                    print(f"[red]Failed ({formatted})[/]")

                break

            response_lengths = [
                len(model.tokenizer.encode(response)) for response in responses
            ]
            performance = sum(response_lengths) / (end_time - start_time)

            print(f"[green]Ok[/] ([bold]{performance:.0f}[/] tokens/s)")

            if performance > best_performance:
                best_batch_size = batch_size
                best_performance = performance

            batch_size *= 2

        settings.batch_size = best_batch_size
        if model.layer_stream is not None:
            empty_cache()
        print(f"* Chosen batch size: [bold]{settings.batch_size}[/]")

    if settings.response_prefix is None:
        print()
        print(
            f"Loading response prefix test prompts from [bold]{format_dataset_specification(settings.response_prefix_test_prompts)}[/]..."
        )
        response_prefix_test_prompts = load_prompts(
            settings,
            settings.response_prefix_test_prompts,
        )
        print(f"* [bold]{len(response_prefix_test_prompts)}[/] prompts loaded")

        def prefix_responses():
            if setup_engine is not None:
                return setup_engine.responses(response_prefix_test_prompts, prefix=True)
            return model.get_responses_batched(response_prefix_test_prompts)

        print()
        print(
            "Checking chat template for a closed Chain-of-Thought block or an initializer..."
        )

        # Detect if the model's chat template inserts a closed Chain-of-Thought block
        # (e.g. <think></think>) or an initializer (e.g. <think>) on its own at the end
        # of the user's prompt by using a dummy prompt.
        # If a full closed block is found, no response prefix is required. If only an
        # initializer is found, we use the finalizer as the response prefix (e.g. </think>)
        # so that when it's concatenated, it completes the closed CoT block.
        # LiquidAI's LFM2.5 models and Qwen's Qwen3.5 models do this by
        # inserting the CoT initializer to enable thinking by default.
        #
        # If the model supports system messages, we provide a custom one to
        # override the default system instructions for this case. Because they
        # may contain CoT examples like '[THINK]...[/THINK]', which would trigger
        # false-positive matches when searching in the dummy prompt (e.g. Mistral-3).
        dummy_messages = []
        if model.supports_system_role:
            dummy_messages.append(
                {"role": "system", "content": "You are a helpful assistant."}
            )
        dummy_messages.append({"role": "user", "content": "This is a dummy prompt."})

        # This cast is valid because str is the return type
        # for a single chat operation with tokenize=False.
        dummy_prompt = cast(
            str,
            model.tokenizer.apply_chat_template(
                dummy_messages,
                add_generation_prompt=True,
                tokenize=False,
            ),
        )

        cot_skip_applied = False

        for cot_initializer, cot_finalizer in settings.chain_of_thought_blocks:
            # Check if the chat template already inserts the full closed CoT block
            # (e.g. When thinking is disabled by the chat template).
            # Smaller variants like Qwen/Qwen3.5-2B do this by inserting the full
            # CoT block to disable thinking by default, while larger variants only
            # insert the initializer to enable thinking by default (>=4B).
            # We allow arbitrary characters and whitespaces, including newlines via
            # re.DOTALL between the initializer and the finalizer.
            # This makes the logic more generic for patterns which pre-fill
            # some text (e.g. <think>Some instruction</think>).
            pattern_closed = (
                rf"{re.escape(cot_initializer)}.*{re.escape(cot_finalizer)}"
            )
            if re.search(pattern_closed, dummy_prompt, flags=re.DOTALL):
                settings.response_prefix = ""
                print(
                    f"* Chat template inserts full closed CoT block [bold]{escape(repr(cot_initializer + cot_finalizer))}[/]"
                )
                print("* Response prefix is not required")
                cot_skip_applied = True
                break

            if cot_initializer in dummy_prompt:
                # The chat template already inserted the initializer, so we just
                # supply the finalizer as the response prefix. So that when
                # concatenated to the prompts during generation, it forms a full
                # closed CoT block (e.g. <think></think>).
                # Passing a full closed CoT block for models which only insert the
                # initializer is wrong, resulting in: '<think>\n<think></think>\n\n'
                # during the generation for Qwen3.5 models (>=4B) as an example.
                # Any trailing whitespaces will be handled by the
                # 'Rechecking with prefix' logic below.
                settings.response_prefix = cot_finalizer
                print(
                    f"* Chat template inserts CoT initializer: [bold]{escape(repr(cot_initializer))}[/]"
                )
                print(
                    f"* Remaining CoT finalizer: [bold]{escape(repr(cot_finalizer))}[/]"
                )
                cot_skip_applied = True
                break

        if not cot_skip_applied:
            print("* None found")

        # Fallback to inference for models like mistral-3 which are specifically
        # instructed to generate the CoT block using the system prompt in their
        # chat template, instead of inserting an initializer at the end of
        # the user prompt like the case above. The test prompts do not
        # override the system prompt, so here we expect the model to generate
        # the initializer, which we then close using the finalizer.
        # Some models may inherently generate the CoT block simply due
        # to their training, regardless of instructions.
        if settings.response_prefix is None:
            print()
            print("Checking for common response prefix...")
            responses = prefix_responses()

            # Despite being located in os.path, commonprefix actually performs
            # a naive string operation without any path-specific logic,
            # which is exactly what we need here. Trailing spaces are removed
            # to avoid issues where multiple different tokens that all start
            # with a space character lead to the common prefix ending with
            # a space, which would result in an uncommon tokenization.
            settings.response_prefix = commonprefix(responses).rstrip(" ")

            if settings.response_prefix:
                print(
                    f"* Prefix found: [bold]{escape(repr(settings.response_prefix))}[/]"
                )

                for (
                    cot_initializer,
                    cot_finalizer,
                ) in settings.chain_of_thought_blocks:
                    if settings.response_prefix.startswith(cot_initializer):
                        settings.response_prefix = cot_initializer + cot_finalizer
                        print(
                            f"* Closed Chain-of-Thought block: [bold]{escape(repr(settings.response_prefix))}[/]"
                        )
                        cot_skip_applied = True
                        break
            else:
                print("* None found")

        # Only recheck if we actually supply a prefix to find any missed whitespaces
        # like '</think>' (supplied finalizer) or '[THINK][/THINK]' (supplied closed CoT
        # block for models instructed to think, e.g. mistral-3).
        # When the chat template already inserts a full closed block, response_prefix is ""
        # and rechecking is not required. Otherwise it would just run inference
        # and set common words as the response_prefix (e.g. 'Sure,', 'I cannot').
        if cot_skip_applied and settings.response_prefix:
            # When using a Chain-of-Thought skip, we need to check that the prefix
            # is actually complete (e.g. not missing a trailing newline).
            print("* Rechecking with prefix...")
            responses = prefix_responses()
            from .trial_controls import whitespace_extension
            additional_prefix = whitespace_extension(responses)
            if additional_prefix:
                settings.response_prefix += additional_prefix
                print(
                    f"* Extended prefix found: [bold]{escape(repr(settings.response_prefix))}[/]"
                )

    if quant_setup:
        setup_gpu.close()
        setup_engine = None
        study.set_user_attr("settings", study_settings(settings, portable))
        print(f"* {trial_format} setup unloaded. Keeping the temporary file for trials. Loading BF16 cache...")
        model.layer_stream.populate_cache()

    # A finished study can enter the results menu without regenerating any answers.
    evaluator = Evaluator(settings, model, defer_baseline=layerwise_job)
    refusal_scorer = evaluator.refusal_scorer() if layerwise_job else None

    if settings.evaluate_model is not None:
        print()
        print(f"Loading model [bold]{settings.evaluate_model}[/]...")
        settings.model = settings.evaluate_model
        model.reset_model()
        print("* Evaluating...")
        for name, score in evaluator.get_scores():
            print(f"  * [bold]{name}:[/] [green]{score.rich_display}[/]")
        return

    if not reproduction_mode and not evaluator.get_objective_names():
        print()
        print(
            "[red]No optimization objectives configured.[/] At least one scorer "
            'must set [bold]optimization[/] to "maximize" or "minimize". '
            "See [bold]config.default.toml[/] for details."
        )
        return

    if layerwise_job:
        if study.directions != evaluator.get_objective_directions():
            raise ValueError("The checkpoint and evaluator have different optimization objectives.")
        evaluator.write_settings_to_config()
        study.set_user_attr("settings", study_settings(settings, portable))
        study.set_user_attr("layer_baselines", model.layer_stream.baseline_scores)

    print()
    print("Loading and initializing modifiers...")
    modifier_entries = load_and_init_modifiers(settings, model)

    # `load_and_init_modifiers` currently guarantees that the returned list has exactly one element.
    # This may change in the future when support for multiple modifiers is implemented.
    modifier_entry = modifier_entries[0]
    modifier = modifier_entry.modifier
    modifier_name = modifier_entry.name
    staged = False
    if layerwise_job:
        from .modifiers.staged_ara import StagedARA
        from .modifiers.staged_search import best_under_limit, completed

        staged = isinstance(modifier, StagedARA)
        if staged and evaluator.get_objective_names() != ["Refusals", "KL divergence"]:
            raise ValueError("StagedARA expects Refusals and KL divergence, in that order.")

    def write_plugin_settings_to_config() -> None:
        # Plugins may mutate their settings at any time (e.g. pinning dataset
        # commits during initialization, or resolving values during scoring),
        # so the effective plugin settings are recorded immediately before
        # every serialization of the settings object, to ensure that the
        # serialized settings reflect the exact configuration that was used.
        evaluator.write_settings_to_config()
        modifier.write_settings_to_config(
            "modifier",
            modifier_entry.config.instance_name,
        )

    # Clear cache before starting the optimization study.
    # This should free up memory from temporary objects created while initializing modifiers.
    empty_cache()

    trial_index = 0
    start_index = 0
    start_time = time.perf_counter()

    def objective(trial: Trial) -> tuple[float, ...]:
        nonlocal trial_index
        trial_index += 1
        send("phase", text=f"Trial {trial_index}/{settings.n_trials}   ·   레이어 조합 적용")
        trial.set_user_attr("index", trial_index)

        ctx = Context(settings=settings, model=model)
        parameters = modifier.suggest_parameters(ctx, trial)
        trial.set_user_attr("parameters", parameters.to_dict())

        print()
        print(
            f"[magenta]Running trial [bold]{trial_index}[/] of [bold]{settings.n_trials}[/]...[/]"
        )
        print("* Parameters:")
        for name, value in modifier.render_trial_parameters(trial).items():
            print(f"  * {name} = [bold]{value}[/]")
        print("* Resetting model...")
        modifier.reset_model(ctx)
        print(f"* Modifying model using {modifier_name}...")
        modifier.modify_model(ctx, parameters)
        print("* Evaluating...")
        if refusal_scorer is not None:
            send("phase", text=f"거부율 평가   ·   {len(refusal_scorer.prompts)}문항")
        with trial_adapters(model.layer_stream):
            scores = evaluator.get_scores(trial_number=trial_index)
        objective_values = evaluator.get_objective_values(scores)
        for name, score in scores:
            print(f"  * [bold]{name}:[/] [green]{score.rich_display}[/]")

        elapsed_time = time.perf_counter() - start_time
        remaining_time = (elapsed_time / (trial_index - start_index)) * (
            settings.n_trials - trial_index
        )
        print()
        print(f"[grey50]Elapsed time: [bold]{format_duration(elapsed_time)}[/][/]")
        if trial_index < settings.n_trials:
            print(
                f"[grey50]Estimated remaining time: [bold]{format_duration(remaining_time)}[/][/]"
            )
        trial.set_user_attr(
            "scores",
            evaluator.get_paired_score_records(scores),
        )
        print_memory_usage()

        return objective_values

    def objective_wrapper(trial: Trial) -> tuple[float, ...]:
        try:
            return objective(trial)
        except KeyboardInterrupt:
            # Stop the study gracefully on Ctrl+C.
            trial.study.stop()
            raise TrialPruned()

    def record_preferred(current_study, finished):
        if finished.state != TrialState.COMPLETE:
            return
        limit = modifier.settings.kl_limit
        best = best_under_limit(completed(current_study), limit)
        if best is None:
            print(f"* KL ≤ {limit:g} 조건을 만족한 Trial이 아직 없습니다.")
            return
        number = best.user_attrs["index"]
        if current_study.user_attrs.get("preferred_trial") != number:
            current_study.set_user_attr("preferred_trial", number)
            refusal = best.user_attrs["scores"][0]["score"]["md_display"]
            print(f"[bold green]* KL ≤ {limit:g} 우선 후보  #{number}  "
                  f"거부 {refusal}  KL {best.values[1]:.6f}[/]")

    def budget_used():
        if staged:
            return len(completed(study))
        return sum(t.state != TrialState.WAITING for t in study.trials)

    stop_limits = None

    def update_finished():
        count = budget_used() if staged else sum(t.state.is_finished() for t in study.trials)
        if count == settings.n_trials or (stop_limits and stop_limits.reason == "score_limits"):
            study.set_user_attr("finished", True)

    # Derive objective info from the configured scorers.
    objective_names = evaluator.get_objective_names()

    restored_files = leases.enter_context(ExitStack())
    restored_entries = None

    def selected_text():
        # Materialize only on a merged save, chat or benchmark. Adapter-only
        # actions and a user leaving the results menu need no extra disk space.
        nonlocal trial_base, restored_entries
        if use_quantized and restored_entries is None:
            from .trial_engine import temporary_base
            from .trial_export import restored_text

            if trial_base is None:
                trial_base = trial_files.enter_context(temporary_base(model, study))
            try:
                restored_entries = restored_files.enter_context(restored_text(model, trial_base))
            finally:
                trial_files.close()
                trial_base = None
        return restored_entries

    def selected_weights():
        if use_quantized:
            return model.layer_stream.text_weights(selected_text())
        return nullcontext()

    def prepare_search_baseline(engine):
        if not layerwise_job:
            return
        # Extra trials and reviews can run after a LoRA has been selected.
        if engine is not None:
            engine.baseline = True
        adapter_context = nullcontext() if engine is not None else model.model.disable_adapter()
        with adapter_context:
            evaluator.prepare_baseline()
        study.set_user_attr("layer_baselines", model.layer_stream.baseline_scores)
        if engine is not None:
            engine.baseline = False

    def evaluation_session():
        nonlocal trial_base, restored_entries
        restored_files.close()
        restored_entries = None
        if layerwise_job:
            model.layer_stream.populate_cache()
        if use_quantized:
            from .trial_engine import temporary_base, trial_session

            if trial_base is None:
                trial_base = trial_files.enter_context(temporary_base(model, study))
            return trial_session(model, trial_base)
        return nullcontext()

    def optimize_pending(count: int, *, additional=False) -> None:
        nonlocal start_time, trial_base, stop_limits
        stop_limits = None
        if count <= 0:
            return
        callbacks = [record_preferred] if staged else []
        if staged and not additional and (settings.trial_stop_max_scores or settings.optimization_time_limit):
            from .trial_controls import StopLimits
            stop_limits = StopLimits(settings.trial_stop_max_scores, settings.optimization_time_limit)
            callbacks.append(stop_limits.after)
        if study.user_attrs.get("optimization_stopped"):
            study.set_user_attr("optimization_stopped", None)
        with evaluation_session() as engine:
            prepare_search_baseline(engine)
            start_time = time.perf_counter()
            try:
                study.optimize(objective_wrapper, n_trials=count, callbacks=callbacks)
                if stop_limits and stop_limits.reason:
                    print(f"* Trial stop · {stop_limits.reason}")
                if staged and settings.n_merged_score_trials and (
                        budget_used() >= settings.n_trials or (stop_limits and stop_limits.reason == "score_limits")):
                    if use_quantized:
                        print("* Automatic merged review requires a BF16 search. Use saved-model review.")
                    else:
                        from .trial_controls import review_top
                        update_finished()
                        review_top(study, completed(study), settings.n_merged_score_trials,
                                   modifier.settings.kl_limit, model, evaluator, modifier, settings)
            except BaseException:
                trial_files.close()
                trial_base = None
                raise
            finally:
                if model.layer_stream is not None and model.layer_stream.qwen4:
                    model.layer_stream._kl_prefix = None

    def run_review(selected, saved_folder=None):
        nonlocal trial_base, restored_entries
        from .trial_review import review, review_saved

        if refusal_scorer is None:
            raise ValueError("The ordered layerwise refusal evaluation is required.")
        try:
            if saved_folder is None:
                with evaluation_session() as engine:
                    prepare_search_baseline(engine)
                    record = review(refusal_scorer, model, selected, engine=engine)
            else:
                restored_files.close()
                restored_entries = None
                digest = study.user_attrs.get("trial_base_sha256") if use_quantized else None
                record = review_saved(refusal_scorer, model, selected, saved_folder, digest)
        finally:
            trial_files.close()
            trial_base = None
        # Preserve historical objectives, the Pareto front and the trial budget.
        study.set_user_attr(f"audit_{record['role']}_{selected.user_attrs['index']}", record)

    if not reproduction_mode:
        if study is None:
            study = open_study(evaluator.get_objective_directions())

        write_plugin_settings_to_config()
        study.set_user_attr("settings", study_settings(settings, portable))
        study.set_user_attr("finished", False)

        if model.layer_stream is not None and not staged and not study.trials:
            # Include the local optimum in the global evaluation budget.
            study.enqueue_trial(modifier.local_best_plan())
        start_index = trial_index = budget_used()
        if staged and start_index:
            record_preferred(study, completed(study)[-1])
        if start_index > 0:
            print()
            print("Resuming existing study.")

        try:
            optimize_pending(settings.n_trials - start_index)
        except KeyboardInterrupt:
            # This additional handler takes care of the small chance that KeyboardInterrupt
            # is raised just between trials, which wouldn't be caught by the handler
            # defined in objective_wrapper above.
            pass
        update_finished()

    trial_loop_active = True

    while trial_loop_active:
        from .disk_guard import stopped
        if stopped():
            raise KeyboardInterrupt
        if not reproduction_mode:
            # If no trials at all have been evaluated, the study must have been stopped
            # by pressing Ctrl+C while the first trial was running. In this case, we just
            # re-raise the interrupt to invoke the standard handler defined below.
            completed_trials = [
                t for t in study.trials if t.state == TrialState.COMPLETE
            ]
            if not completed_trials:
                raise KeyboardInterrupt

            # Best trials isn't sorted, so sort by all the scores in non-decreasing order.
            sorted_trials = sorted(
                study.best_trials,
                key=lambda trial: tuple(
                    next(
                        (
                            score["score"]["value"]
                            for score in trial.user_attrs["scores"]
                            if score["name"] == name
                        ),
                        None,
                    )
                    for name in objective_names
                ),
            )

            preferred = best_under_limit(completed_trials, modifier.settings.kl_limit) if staged else None

            def format_trial_title(trial: FrozenTrial) -> str:
                prefix = f"[Trial {trial.user_attrs['index']:>3}]"
                if preferred is not None and trial.number == preferred.number:
                    prefix += f" ★ KL≤{modifier.settings.kl_limit:g} 우선 후보"

                # We don't directly use the trial.values here since we need to show the
                # CLI-formatted versions, which are stored in the trial's user attributes.
                score_parts: list[str] = []
                for score in trial.user_attrs["scores"]:
                    name = score["name"]
                    value = Text.from_markup(score["score"]["rich_display"]).plain
                    score_parts.append(f"{name}: {value}")

                return f"{prefix} " + ", ".join(score_parts)

            choices = [
                Choice(title=format_trial_title(trial), value=trial)
                for trial in sorted_trials
            ]

            if refusal_scorer is not None:
                choices.append(Choice(title="Review any completed trial by number", value="review_index"))

            choices.append(
                Choice(
                    title="Run additional trials",
                    value="continue",
                )
            )

            choices.append(
                Choice(
                    title="Exit program",
                    value="",
                )
            )

            print()
            print("[bold green]Optimization finished![/]")

            if settings.trial_index is None:
                print()
                print(
                    "The following trials resulted in Pareto optimal combinations of the optimization objectives. "
                    "After selecting a trial, you will be able to save the model, upload it to Hugging Face, "
                    "chat with it to test how well it works, or run standard benchmarks on it. "
                    "You can return to this menu later to select a different trial. "
                )

        while trial_loop_active:
            review_only = False
            # Ensure a predefined trial is only processed once.
            if settings.trial_index is not None:
                trial_loop_active = False

            if reproduction_mode:
                trial = create_trial(
                    values=[],
                    user_attrs={
                        "parameters": reproduction_information["parameters"],
                        "scores": reproduction_information["scores"],
                    },
                )

                print()
                print("Restoring model from reproduction information...")
            else:
                if settings.trial_index is None:
                    print()

                trial = ask_if_unset(
                    None
                    if settings.trial_index is None
                    else sorted_trials[settings.trial_index],
                    questionary.select(
                        "Which trial do you want to use?",
                        choices=choices,
                        style=Style([("highlighted", "reverse")]),
                    ),
                )

                if trial is None or trial == "":
                    return

                if trial == "review_index":
                    number = questionary.text("Completed trial number to review").ask()
                    if not number:
                        continue
                    trial = next((t for t in completed_trials
                                  if str(t.user_attrs["index"]) == number.strip()), None)
                    if trial is None:
                        print("[yellow]No completed trial with that number.[/]")
                        continue
                    review_only = True

                if trial == "continue":
                    while True:
                        try:
                            n_additional_trials = ask_if_unset(
                                settings.n_additional_trials,
                                questionary.text(
                                    "How many additional trials do you want to run?"
                                ),
                            )
                            if n_additional_trials is None or n_additional_trials == "":
                                n_additional_trials = 0
                                break
                            n_additional_trials = int(n_additional_trials)
                            if n_additional_trials > 0:
                                break
                            print("[red]Please enter a number greater than 0.[/]")
                        except ValueError:
                            print("[red]Please enter a number.[/]")

                    if n_additional_trials == 0:
                        continue

                    settings.n_trials = (budget_used() if staged else len(study.trials)) + n_additional_trials
                    write_plugin_settings_to_config()
                    study.set_user_attr("settings", study_settings(settings, portable))
                    study.set_user_attr("finished", False)

                    try:
                        if staged:
                            trial_index = budget_used()
                        start_index = trial_index
                        optimize_pending(n_additional_trials, additional=True)
                    except KeyboardInterrupt:
                        pass

                    update_finished()

                    break

                print()
                print(
                    f"Restoring model from trial [bold]{trial.user_attrs['index']}[/]..."
                )

            print("* Parameters:")
            for name, value in modifier.render_trial_parameters(trial).items():
                print(f"  * {name} = [bold]{value}[/]")

            # Per https://github.com/huggingface/peft/issues/868#issuecomment-1820642893
            # once a LoRA is merged it's expected to be empty. Provide a utility function
            # to restore the previous LoRA-ified state.
            def reset_trial_model():
                ctx = Context(settings=settings, model=model)
                print("* Resetting model...")
                modifier.reset_model(ctx)
                print(f"* Modifying model using {modifier_name}...")
                parameters = modifier.parameters_class.from_dict(
                    trial.user_attrs["parameters"]
                )
                modifier.modify_model(ctx, parameters)

            reset_trial_model()
            if layerwise_job:
                print(f"* 선택한 Trial의 병합 기준 [bold]{trial_format or 'BF16'}[/]")

            action_loop_active = True
            standard_actions = [] if review_only else [
                Choice(title="Save the model to a local folder", value="save"),
                Choice(title="Upload the model to Hugging Face", value="upload"),
                Choice(title="Chat with the model", value="chat"),
                Choice(title="Benchmark the model", value="benchmark"),
            ]
            review_choices = [
                Choice(title="Review baseline and trial in search precision", value="review"),
                Choice(title="Review saved BF16 model (slow)", value="review_saved"),
            ] if refusal_scorer is not None else []

            while action_loop_active:
                # Ensure a predefined action is only executed once.
                if settings.model_action is not None:
                    action_loop_active = False

                if settings.model_action is None:
                    print()

                action = ask_if_unset(
                    settings.model_action,
                    questionary.select(
                        f"What do you want to do with the {settings.modified_model_type} model?",
                        choices=[
                            *standard_actions,
                            *review_choices,
                            Choice(
                                title="Exit program"
                                if reproduction_mode
                                else "Return to the trial selection menu",
                                value="",
                            ),
                        ],
                        style=Style([("highlighted", "reverse")]),
                    ),
                )

                if action is None or action == "":
                    if reproduction_mode:
                        return
                    else:
                        break

                # All actions are wrapped in a try/except block so that if an error occurs,
                # another action can be tried, instead of the program crashing and losing
                # the optimized model.
                try:
                    if layerwise_job and action in ("save", "upload", "chat", "benchmark"):
                        model.layer_stream.populate_cache()
                    match action:
                        case "review" | "review_saved":
                            folder = None
                            if action == "review_saved":
                                folder = questionary.path("Folder with merged safetensors",
                                                          default=str(OUTPUT), only_directories=True).ask()
                                if not folder:
                                    continue
                            try:
                                run_review(trial, folder)
                            except KeyboardInterrupt:
                                print("[yellow]Review stopped. Original trial scores retained.[/]")
                        case "save":
                            save_directory = ask_if_unset(
                                settings.save_directory,
                                questionary.path(
                                    "Path to the folder:",
                                    default=str(OUTPUT) if layerwise_job else "",
                                    only_directories=True,
                                ),
                            )
                            if not save_directory:
                                continue

                            strategy = obtain_export_strategy(settings, model)
                            if strategy is None:
                                continue

                            kl_log = None
                            if model.layer_stream is not None:
                                destination = Path(save_directory).resolve()
                                if (destination.is_relative_to(model.layer_stream.store.root)
                                        or export_directory_in_use(destination)):
                                    raise ValueError("Choose a new or empty folder for the selected trial.")
                            if strategy == ExportStrategy.ADAPTER:
                                print("Saving LoRA adapter...")
                                model.model.save_pretrained(
                                    save_directory,
                                    max_shard_size=settings.max_shard_size,
                                    save_embedding_layers=False if model.layer_stream is not None else "auto",
                                )
                            else:
                                print("Saving merged model...")
                                if model.layer_stream is not None:
                                    from .trial_export import save_trial

                                    # A merged export streams the exact evaluated codes into
                                    # both files. Drop any previous interactive BF16 scratch.
                                    restored_files.close()
                                    restored_entries = None
                                    if use_quantized and trial_base is None:
                                        from .trial_engine import temporary_base
                                        trial_base = trial_files.enter_context(temporary_base(model, study))
                                    digest = study.user_attrs.get("trial_base_sha256") if use_quantized else None
                                    try:
                                        kl_log = save_trial(evaluator, trial, destination, trial_base, digest)
                                    finally:
                                        trial_files.close()
                                        trial_base = None
                                else:
                                    merged_model = model.get_merged_model()
                                    merged_model.save_pretrained(
                                        save_directory,
                                        max_shard_size=settings.max_shard_size,
                                    )
                                    del merged_model
                                empty_cache()
                                if model.layer_stream is None:
                                    model.tokenizer.save_pretrained(save_directory)
                                    if model.processor is not None:
                                        model.processor.save_pretrained(save_directory)

                            if model.layer_stream is not None:
                                with (Path(save_directory) / "layerwise-ara.json").open("x", encoding="utf8") as f:
                                    json.dump({
                                        "trial": trial.user_attrs.get("index"),
                                        "refusal_precision": trial_format or "BF16",
                                        "export_kind": "adapter" if strategy == ExportStrategy.ADAPTER else "merged",
                                        "export_kl": kl_log,
                                        "plan": trial.user_attrs["parameters"],
                                        "scores": trial.user_attrs["scores"],
                                    }, f, ensure_ascii=False, indent=2)

                            print(f"Model saved to [bold]{save_directory}[/].")

                            if reproduction_mode:
                                print("Verifying hashes of weight files...")

                                for (
                                    filename,
                                    original_sha256,
                                ) in reproduction_information["hashes"].items():
                                    file_path = Path(save_directory) / filename

                                    if file_path.exists():
                                        sha256 = get_file_sha256(file_path)

                                        if sha256.lower() == original_sha256.lower():
                                            print(
                                                f"[bold]{filename}:[/] [green]Hash matches[/]"
                                            )
                                        else:
                                            print(
                                                f"[bold]{filename}:[/] [yellow]Hash doesn't match[/]"
                                            )
                                    else:
                                        print(
                                            f"[bold]{filename}:[/] [red]File not found[/]"
                                        )

                            if strategy != ExportStrategy.ADAPTER and model.layer_stream is None:
                                reset_trial_model()

                        case "upload":
                            # We don't use huggingface_hub.login() because that stores the token on disk,
                            # and since this program will often be run on rented or shared GPU servers,
                            # it's better to not persist credentials.
                            token = huggingface_hub.get_token()
                            if not token:
                                # NOTE: Unlike for most other values obtained from interactive inputs, it is
                                #       not possible to set the token via the settings. This is a security
                                #       precaution to prevent exporting the token under all circumstances.
                                #       For scripting, the correct way to set the token is through the HF_TOKEN
                                #       environment variable, or through the HF token file.
                                token = questionary.password(
                                    "Hugging Face access token:"
                                ).ask()
                            if not token:
                                continue

                            user = huggingface_hub.whoami(token)
                            fullname = user.get(
                                "fullname",
                                user.get("name", "unknown user"),
                            )
                            email = user.get("email", "no email found")
                            print(f"Logged in as [bold]{fullname} ({email})[/]")

                            repo_id = ask_if_unset(
                                settings.upload_repo_id,
                                questionary.text(
                                    "Name of repository:",
                                    default=f"{user['name']}/{Path(settings.model).name}-heretic",
                                ),
                            )
                            if not repo_id:
                                continue

                            visibility = ask_if_unset(
                                None
                                if settings.upload_repo_private is None
                                else (
                                    "Private"
                                    if settings.upload_repo_private
                                    else "Public"
                                ),
                                questionary.select(
                                    "Should the repository be public or private?",
                                    choices=[
                                        "Public",
                                        "Private",
                                    ],
                                    style=Style([("highlighted", "reverse")]),
                                ),
                            )
                            if visibility is None:
                                continue
                            private = visibility == "Private"

                            strategy = obtain_export_strategy(settings, model)
                            if strategy is None:
                                continue

                            # Reproducibility requires that the model and all datasets
                            # are available on the Hugging Face Hub (not local paths),
                            # that all datasets are pinned to a commit (an unpinned
                            # dataset was likely loaded from a local cache), and that
                            # only built-in plugins are used (external plugins cannot
                            # be resolved when reproducing).
                            dataset_specifications: list[DatasetSpecification] = [
                                *evaluator.get_dataset_specifications(),
                                *modifier.get_dataset_specifications(),
                            ]
                            is_reproducible = (
                                is_hf_path(settings.model)
                                and all(
                                    is_dataset_specification_reproducible(specification)
                                    for specification in dataset_specifications
                                )
                                and evaluator.all_scorers_reproducible()
                                and evaluator.all_scorers_builtin()
                                and modifier.reproducible
                                and is_builtin_plugin(modifier_entry.config.plugin)
                                and not reproduction_mode
                            )

                            if is_reproducible:
                                if settings.upload_reproducibility_information is None:
                                    print(
                                        "Heretic can add information to the repository that allows others to reproduce the model. "
                                        "This is optional, but valuable to the community as both a learning tool and to preserve computational work already done. "
                                        "Guaranteeing reproducibility requires basic system information (Python and OS version, CPU and GPU/accelerator info) "
                                        "as tensor operations can give different results in different system environments. "
                                        "[bold]The information does not include any file system paths or other private data.[/]"
                                    )

                                reproducibility_information = ask_if_unset(
                                    settings.upload_reproducibility_information,
                                    questionary.select(
                                        "Which reproducibility information do you want to add?",
                                        choices=[
                                            Choice(
                                                title="Full: Settings, package versions, and system information",
                                                value="full",
                                            ),
                                            Choice(
                                                title="Basic: Settings and package versions",
                                                value="basic",
                                            ),
                                            Choice(
                                                title="Don't add any reproducibility information",
                                                value="none",
                                            ),
                                        ],
                                        style=Style([("highlighted", "reverse")]),
                                    ),
                                )
                                if reproducibility_information is None:
                                    continue
                            else:
                                reproducibility_information = "none"

                            if strategy == ExportStrategy.ADAPTER:
                                print("Uploading LoRA adapter...")
                                model.model.push_to_hub(
                                    repo_id,  # ty: ignore[invalid-argument-type]
                                    private=private,
                                    max_shard_size=settings.max_shard_size,
                                    token=token,
                                )
                            else:
                                print("Uploading merged model...")
                                merged_model = model.get_merged_model()
                                merged_model.push_to_hub(
                                    repo_id,  # ty: ignore[invalid-argument-type]
                                    private=private,
                                    max_shard_size=settings.max_shard_size,
                                    token=token,
                                )
                                del merged_model
                                empty_cache()
                                model.tokenizer.push_to_hub(
                                    repo_id,
                                    private=private,
                                    token=token,
                                )
                                if model.processor is not None:
                                    model.processor.push_to_hub(
                                        repo_id,
                                        private=private,
                                        token=token,
                                    )

                            if is_hf_path(settings.model):
                                card = ModelCard.load(settings.model)
                            else:
                                card_path = (
                                    Path(settings.model)
                                    / huggingface_hub.constants.REPOCARD_NAME
                                )
                                if card_path.exists():
                                    card = ModelCard.load(card_path)
                                else:
                                    card = None

                            if card is not None:
                                if card.data is None:
                                    card.data = ModelCardData()
                                if card.data.tags is None:
                                    card.data.tags = []
                                if "heretic" not in card.data.tags:
                                    card.data.tags.append("heretic")
                                for tag in settings.upload_tags:
                                    if tag not in card.data.tags:
                                        card.data.tags.append(tag)
                                if (
                                    reproducibility_information != "none"
                                    and "reproducible" not in card.data.tags
                                ):
                                    card.data.tags.append("reproducible")

                                # Must be a Hugging Face Hub repository ID,
                                # so local paths are excluded.
                                if is_hf_path(settings.model):
                                    card.data.base_model = settings.model

                                card.text = (
                                    get_readme_intro(
                                        settings,
                                        modifier,
                                        trial,
                                        reproducibility_information != "none",
                                    )
                                    + card.text
                                )
                                card.push_to_hub(repo_id, token=token)

                            if reproducibility_information != "none":
                                # Record the final effective plugin settings so that the
                                # exported config.toml and reproduce.json reflect the exact
                                # configuration that was used.
                                write_plugin_settings_to_config()
                                # Refresh the settings stored in the study journal to allow
                                # continuation with the current plugin state.
                                study.set_user_attr(
                                    "settings",
                                    settings.model_dump_json(),
                                )

                                # Set the number of trials to the number of actual completed trials
                                # for the reproduction configuration.
                                # These updates are deliberately *not* written to the journal,
                                # because the purpose of the journal is continuing the study with
                                # more trials, and potentially choosing a different export strategy.
                                settings.n_trials = len(study.trials)
                                current_export_strategy = settings.export_strategy
                                settings.export_strategy = strategy

                                try:
                                    upload_reproduce_folder(
                                        repo_id,
                                        settings,
                                        dataset_specifications,
                                        token,
                                        checkpoint_path=study_checkpoint_file,
                                        trial=trial,
                                        include_system_information=(
                                            reproducibility_information == "full"
                                        ),
                                    )
                                finally:
                                    settings.export_strategy = current_export_strategy

                            print(f"Model uploaded to [bold]{repo_id}[/].")

                            if reproduction_mode:
                                print("Verifying hashes of weight files...")

                                api = HfApi()
                                model_info = api.model_info(
                                    repo_id,
                                    files_metadata=True,
                                    token=token,
                                )

                                if not model_info.siblings:
                                    raise RuntimeError(
                                        "Could not fetch uploaded model hashes."
                                    )

                                for (
                                    filename,
                                    original_sha256,
                                ) in reproduction_information["hashes"].items():
                                    file_found = False

                                    for file in model_info.siblings:
                                        if file.rfilename == filename:
                                            sha256 = getattr(file, "lfs", {}).get(
                                                "sha256"
                                            )
                                            if not sha256:
                                                raise RuntimeError(
                                                    "Could not fetch uploaded model hashes."
                                                )

                                            if (
                                                sha256.lower()
                                                == original_sha256.lower()
                                            ):
                                                print(
                                                    f"[bold]{filename}:[/] [green]Hash matches[/]"
                                                )
                                            else:
                                                print(
                                                    f"[bold]{filename}:[/] [yellow]Hash doesn't match[/]"
                                                )

                                            file_found = True
                                            break

                                    if not file_found:
                                        print(
                                            f"[bold]{filename}:[/] [red]File not found[/]"
                                        )

                            if strategy != ExportStrategy.ADAPTER:
                                reset_trial_model()

                        case "chat":
                            print()
                            print(
                                "[cyan]Press Ctrl+C at any time to return to the menu.[/]"
                            )

                            chat = [
                                {"role": "system", "content": settings.system_prompt},
                            ]

                            while True:
                                try:
                                    message = questionary.text(
                                        "User:",
                                        qmark=">",
                                    ).unsafe_ask()
                                    if not message:
                                        break
                                    chat.append({"role": "user", "content": message})

                                    print("[bold]Assistant:[/] ", end="")
                                    with selected_weights():
                                        response = model.stream_chat_response(chat)
                                    chat.append(
                                        {"role": "assistant", "content": response}
                                    )
                                except (KeyboardInterrupt, EOFError):
                                    # Ctrl+C/Ctrl+D
                                    break

                        case "benchmark":
                            benchmarks = questionary.checkbox(
                                "Which benchmarks do you want to run?",
                                [
                                    Choice(
                                        title=f"{benchmark.name}: {benchmark.description}",
                                        value=benchmark,
                                    )
                                    for benchmark in settings.benchmarks
                                ],
                                style=Style([("highlighted", "reverse")]),
                            ).ask()
                            if not benchmarks:
                                continue

                            scope = questionary.select(
                                (
                                    f"Do you want to benchmark the original model along with the {settings.modified_model_type} model? "
                                    "Benchmarking both models allows you to compare the scores, but it takes twice as much time."
                                ),
                                choices=[
                                    f"Benchmark only the {settings.modified_model_type} model",
                                    "Benchmark both models",
                                ],
                                style=Style([("highlighted", "reverse")]),
                            ).ask()
                            if scope is None:
                                continue
                            benchmark_original_model = scope == "Benchmark both models"

                            hflm = HFLM(
                                pretrained=model.model,
                                tokenizer=model.tokenizer,  # ty:ignore[invalid-argument-type]
                                batch_size="auto",
                            )

                            table = Table()
                            table.add_column("Benchmark")
                            table.add_column("Metric")
                            if benchmark_original_model:
                                table.add_column("This model", justify="right")
                                table.add_column("Original model", justify="right")
                            else:
                                table.add_column("Value", justify="right")

                            def format_value(value: Any) -> str:
                                if isinstance(
                                    value,
                                    (float, np.floating),
                                ):
                                    return f"{value:.4f}"
                                else:
                                    return f"{value}"

                            try:
                                first_benchmark = True

                                for benchmark in benchmarks:
                                    print(
                                        f"Running benchmark [bold]{benchmark.name}[/]..."
                                    )

                                    def get_results() -> dict[str, Any]:
                                        results = lm_eval.simple_evaluate(
                                            model=hflm,
                                            tasks=[benchmark.task],
                                        )
                                        return results["results"][benchmark.task]

                                    with selected_weights():
                                        results = get_results()
                                    if benchmark_original_model:
                                        with model.model.disable_adapter():  # ty:ignore[call-non-callable]
                                            original_results = get_results()

                                    first_row = True

                                    for metric, value in results.items():
                                        # Skip non-metrics.
                                        if metric in ["name", "alias", "sample_len"]:
                                            continue

                                        if first_row and not first_benchmark:
                                            if benchmark_original_model:
                                                table.add_row("", "", "", "")
                                            else:
                                                table.add_row("", "", "")

                                        cells = [
                                            benchmark.name if first_row else "",
                                            metric,
                                            format_value(value),
                                        ]
                                        if benchmark_original_model:
                                            cells.append(
                                                format_value(original_results[metric])
                                            )
                                        table.add_row(*cells)

                                        first_row = False
                                        first_benchmark = False
                            except KeyboardInterrupt:
                                pass

                            # The benchmark run might have been cancelled by the user
                            # before any benchmark was completed, so we only print results
                            # if there actually are some.
                            if table.rows:
                                print(table)

                except Exception as error:
                    formatted = format_exception(error)
                    if "\n" in formatted:
                        print(f"[red]Error:\n{formatted}[/]")
                    else:
                        print(f"[red]Error: {formatted}[/]")


def main():
    # Install Rich traceback handler.
    install()

    from .disk_guard import watch
    from .tui_bridge import send, disk_request

    try:
        with watch(lambda drive: send("disk_low", drive=drive), disk_request()):
            run()
    except BaseException as error:
        # Transformers appears to handle KeyboardInterrupt (or BaseException)
        # internally in some places, which can re-raise a different error in the handler,
        # masking the root cause. We therefore check both the error itself and its context.
        if isinstance(error, KeyboardInterrupt) or isinstance(
            error.__context__, KeyboardInterrupt
        ):
            print()
            print("[red]Shutting down...[/]")
        else:
            raise
