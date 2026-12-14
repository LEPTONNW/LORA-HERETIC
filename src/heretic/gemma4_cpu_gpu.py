# SPDX-License-Identifier: AGPL-3.0-or-later

from collections.abc import Iterator
from functools import partial
from os import environ
from typing import Any

import psutil
import torch
from accelerate import init_empty_weights
from accelerate.hooks import (
    AlignDevicesHook,
    SequentialHook,
    add_hook_to_module,
    remove_hook_from_module,
)
from accelerate.utils import set_module_tensor_to_device
from torch import Tensor
from torch.nn import Module
from transformers import AutoConfig, PreTrainedModel

from .dense_weight_streaming import Bf16WeightStreamer

CPU_GPU_DEVICE_MAP = "gemma4-cpu-gpu"


def _align_hooks(hook: object) -> Iterator[AlignDevicesHook]:
    if isinstance(hook, AlignDevicesHook):
        yield hook
    elif isinstance(hook, SequentialHook):
        for child in hook.hooks:
            yield from _align_hooks(child)


def _keep_experts_on_cpu(model: PreTrainedModel, layers: list[Module]) -> None:
    # The initial loader places the experts in RAM, but represents offloaded
    # parameters with meta tensors. Keep their existing backing tensors.
    expert_weights: list[tuple[Module, str, Tensor]] = []
    for layer in layers:
        experts = layer.experts
        for name, param in experts.named_parameters(recurse=False):
            if not param.is_meta:
                continue
            for hook in _align_hooks(getattr(experts, "_hf_hook", None)):
                if hook.offload and hook.weights_map is not None:
                    if name in hook.original_devices:
                        expert_weights.append((experts, name, hook.weights_map[name]))
                        break
            else:
                raise RuntimeError(f"Could not recover CPU expert weight {name!r}.")

    remove_hook_from_module(model, recurse=True)
    for experts, name, weight in expert_weights:
        if experts.get_parameter(name).is_meta:
            set_module_tensor_to_device(experts, name, "cpu", value=weight)

    for layer in layers:
        if any(param.device.type != "cpu" for param in layer.experts.parameters()):
            raise RuntimeError("Expected all routed expert weights to be resident on CPU.")
        if any(param.device.type != "cuda" for param in layer.mlp.parameters()):
            raise RuntimeError("Expected the shared Gemma MLP to be resident on CUDA.")


def _expert_device_map(model: Module, expert_paths: list[str]) -> dict[str, int | str]:
    experts = set(expert_paths)
    split_parents = {
        ".".join(parts[:depth])
        for path in expert_paths
        for parts in (path.split("."),)
        for depth in range(len(parts))
    }
    placement: dict[str, int | str] = {}

    def visit(module: Module, name: str) -> None:
        if name not in split_parents:
            placement[name] = "cpu" if name in experts else 0
            return
        prefix = f"{name}." if name else ""
        for param in module.named_parameters(recurse=False):
            placement[prefix + param[0]] = 0
        for buffer in module.named_buffers(recurse=False):
            placement[prefix + buffer[0]] = 0
        for child_name, child in module.named_children():
            visit(child, prefix + child_name)

    visit(model, "")
    if not experts.issubset(placement):
        raise ValueError("Could not identify the routed experts in this Gemma checkpoint.")
    return placement


def _grouped_experts_forward(
    experts: Module,
    hidden_states: Tensor,
    top_k_index: Tensor,
    top_k_weights: Tensor,
) -> Tensor:
    # Mathematically equivalent to the eager Gemma4TextExperts.forward loop,
    # but routes all (token, expert) pairs through two torch._grouped_mm calls
    # instead of a per-expert Python loop. On a 16-core CPU this measures
    # ~2.5x faster at batch 32 and ~6x at batch 128 (sweep: 8 threads best).
    # Numerically equivalent within bf16 rounding (~0.5% max rel. diff vs eager).
    num_experts = experts.num_experts
    num_tokens = hidden_states.shape[0]
    top_k = top_k_index.shape[1]

    flat_expert = top_k_index.reshape(-1)
    flat_token = torch.arange(num_tokens, device=hidden_states.device).repeat_interleave(top_k)
    flat_weight = top_k_weights.reshape(-1)

    # The Gemma4 router's topk never emits the num_experts sentinel class the
    # eager loop skips, but filter it anyway for exact equivalence.
    if int(flat_expert.max()) >= num_experts:
        valid = flat_expert < num_experts
        flat_expert = flat_expert[valid]
        flat_token = flat_token[valid]
        flat_weight = flat_weight[valid]

    order = flat_expert.argsort(stable=True)
    sorted_expert = flat_expert[order]
    sorted_token = flat_token[order]
    sorted_weight = flat_weight[order]
    offsets = torch.bincount(sorted_expert, minlength=num_experts).cumsum(0).to(torch.int32)

    routed_input = hidden_states[sorted_token]
    gate_up = torch._grouped_mm(
        routed_input, experts.gate_up_proj.transpose(1, 2), offs=offsets
    )
    gate, up = gate_up.chunk(2, dim=-1)
    activated = experts.act_fn(gate) * up
    routed_output = torch._grouped_mm(
        activated, experts.down_proj.transpose(1, 2), offs=offsets
    )
    routed_output = routed_output * sorted_weight[:, None]

    final = torch.zeros_like(hidden_states)
    final.index_add_(0, sorted_token, routed_output.to(final.dtype))
    return final


def _parallel_decoder_forward(
    layer: Module,
    shared_stream: torch.cuda.Stream,
    hidden_states: Tensor,
    per_layer_input: Tensor | None = None,
    shared_kv_states: Any = None,
    position_embeddings: Tensor | None = None,
    attention_mask: Tensor | None = None,
    position_ids: Tensor | None = None,
    cache: Any = None,
    **kwargs: Any,
) -> Tensor:
    # Match the upstream Gemma4TextDecoderLayer's attention and residual paths.
    # Only the order and device placement of the independent FFN paths differ.
    residual = hidden_states
    hidden_states, _ = layer.self_attn(
        hidden_states=layer.input_layernorm(hidden_states),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    residual = residual + layer.post_attention_layernorm(hidden_states)

    flat = residual.reshape(-1, residual.shape[-1])
    _, weights, indices = layer.router(flat)
    cpu_input = layer.pre_feedforward_layernorm_2(flat).to("cpu")
    cpu_indices = indices.to("cpu")
    cpu_weights = weights.to("cpu")

    # Stage the routed inputs first. Now the host can run the CPU experts
    # while the independent shared MLP executes on the CUDA stream.
    caller_stream = torch.cuda.current_stream(residual.device)
    shared_stream.wait_stream(caller_stream)
    with torch.cuda.stream(shared_stream):
        shared_output = layer.post_feedforward_layernorm_1(
            layer.mlp(layer.pre_feedforward_layernorm(residual))
        )
    residual.record_stream(shared_stream)

    routed_output = layer.experts(cpu_input, cpu_indices, cpu_weights)
    routed_output = layer.post_feedforward_layernorm_2(
        routed_output.to(residual.device).reshape(residual.shape)
    )
    caller_stream.wait_stream(shared_stream)
    shared_output.record_stream(caller_stream)

    hidden_states = residual + layer.post_feedforward_layernorm(
        shared_output + routed_output
    )
    if layer.hidden_size_per_layer_input:
        per_layer = layer.act_fn(layer.per_layer_input_gate(hidden_states))
        per_layer = layer.per_layer_projection(per_layer * per_layer_input)
        hidden_states = hidden_states + layer.post_per_layer_input_norm(per_layer)
    return hidden_states * layer.layer_scalar


def _fp32_cached_linear(weight: Tensor, cached_weight: Tensor, input: Tensor) -> Tensor:
    cpu_input = input.to("cpu")
    if torch.is_grad_enabled():
        output = torch.nn.functional.linear(cpu_input, weight)
    else:
        with torch.autocast("cpu", enabled=False):
            output = torch.nn.functional.linear(cpu_input.float(), cached_weight)
    return output.to(dtype=input.dtype).to(input.device)


def _install_dense_fp32_cache(
    model: PreTrainedModel, projection_paths: list[str], limit_gib: int
) -> set[str]:
    gib = 1024**3
    available_paths = set(projection_paths)
    cached_paths: set[str] = set()
    cached_bytes = 0

    # Cache complete gate/up pairs. These weights dominate the CPU projections
    # and are outside Heretic's adapter targets.
    for gate in projection_paths:
        if not gate.endswith(".mlp.gate_proj"):
            continue
        up = gate.rsplit(".", 1)[0] + ".up_proj"
        if up not in available_paths:
            continue
        paths = (gate, up)
        modules = tuple(model.get_submodule(path) for path in paths)
        if not all(
            isinstance(module, torch.nn.Linear)
            and module.bias is None
            and module.weight.device.type == "cpu"
            and module.weight.dtype == torch.bfloat16
            for module in modules
        ):
            continue

        pair_bytes = sum(module.weight.numel() * 4 for module in modules)
        available_bytes = psutil.virtual_memory().available - 2 * gib
        if pair_bytes > min(limit_gib * gib - cached_bytes, available_bytes):
            break
        try:
            weights = tuple(module.weight.detach().float() for module in modules)
        except (MemoryError, RuntimeError) as error:
            print(f"[gemma4-cpu-gpu] FP32 cache allocation stopped: {error}")
            break
        for module, cached in zip(modules, weights, strict=True):
            module.forward = partial(_fp32_cached_linear, module.weight, cached)
        cached_paths.update(paths)
        cached_bytes += pair_bytes

    print(
        f"[gemma4-cpu-gpu] CPU dispatch: {torch.backends.cpu.get_cpu_capability()}, "
        f"oneMKL available: {torch.backends.mkl.is_available()}. "
        f"FP32 cache: {cached_bytes / gib:.2f}/{limit_gib} GiB "
        f"across {len(cached_paths) // 2} gate/up pairs"
    )
    return cached_paths


def _load_dense_model(
    model_class: Any, model_path: str, config: Any, **kwargs: Any
) -> PreTrainedModel:
    with init_empty_weights():
        layout = model_class.from_config(
            config, trust_remote_code=kwargs.get("trust_remote_code")
        )

    text_path = "model.language_model" if config.model_type == "gemma4" else "model"
    cpu_projections = (
        ".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj",
        ".mlp.gate_proj", ".mlp.up_proj",
    )
    projection_paths = [
        path for path, module in layout.named_modules()
        if path.startswith(f"{text_path}.layers.")
        and path.endswith(cpu_projections)
        and isinstance(module, torch.nn.Linear)
    ]
    cpu_modules = list(projection_paths)
    if config.model_type == "gemma4":
        cpu_modules.extend(
            f"model.{name}" for name, _ in layout.model.named_children()
            if name != "language_model"
        )

    # Use tensor keys during loading so Accelerate does not install CPU
    # offload hooks on the modules holding the resident CPU weights.
    device_map: dict[str, int | str] = {}
    for parameter_name, _ in layout.named_parameters(remove_duplicate=False):
        device_map[parameter_name] = 0
    for buffer_name, _ in layout.named_buffers(remove_duplicate=False):
        device_map[buffer_name] = 0
    for path in cpu_modules:
        cpu_module = layout.get_submodule(path)
        for parameter_name, _ in cpu_module.named_parameters(remove_duplicate=False):
            device_map[f"{path}.{parameter_name}"] = "cpu"
        for buffer_name, _ in cpu_module.named_buffers(remove_duplicate=False):
            device_map[f"{path}.{buffer_name}"] = "cpu"
    del layout

    kwargs["config"] = config
    kwargs["device_map"] = device_map
    kwargs["use_kernels"] = False
    model = model_class.from_pretrained(model_path, **kwargs)
    remove_hook_from_module(model, recurse=True)

    meta_params = [name for name, param in model.named_parameters() if param.is_meta]
    if meta_params:
        raise RuntimeError(
            f"Dense model has {len(meta_params)} meta parameters after load: {meta_params[:5]}"
        )

    # Keep attention, residuals, KV cache, and ARA target projections on CUDA.
    gpu = model.get_input_embeddings().weight.device
    add_hook_to_module(
        model,
        AlignDevicesHook(execution_device=gpu, skip_keys=["cache", "past_key_values"]),
    )

    # These dense projections are not ARA targets. Their original weights remain
    # registered in RAM, including when Heretic saves or merges the checkpoint.
    projections = [model.get_submodule(path) for path in projection_paths]
    streamer = None
    if environ.get("HERETIC_DENSE_BF16_STREAMING") == "1" and projections and all(
        isinstance(module, torch.nn.Linear)
        and module.bias is None
        and module.weight.device.type == "cpu"
        and module.weight.dtype == torch.bfloat16
        and module.weight.is_contiguous()
        for module in projections
    ):
        try:
            streamer = Bf16WeightStreamer([module.weight for module in projections], gpu)
        except RuntimeError as error:
            print(f"[gemma4-cpu-gpu] BF16 streaming buffers unavailable; using CPU projections: {error}")

    accelerated_paths: set[str] = set()
    if streamer is not None:
        for index, module in enumerate(projections):
            module.forward = partial(streamer.linear, index)
        accelerated_paths.update(projection_paths)
        print(
            f"[gemma4-cpu-gpu] BF16 streaming enabled for {len(projections)} projections: "
            f"{streamer.buffer_bytes / 1024**2:.1f} MiB of CUDA staging "
            "and two pinned host buffers"
        )
    else:
        cache_limit_gib = int(environ.get("HERETIC_DENSE_FP32_CACHE_GIB", "0"))
        if cache_limit_gib > 0:
            accelerated_paths = _install_dense_fp32_cache(model, projection_paths, cache_limit_gib)

    for path in cpu_modules:
        if path in accelerated_paths:
            continue
        add_hook_to_module(
            model.get_submodule(path),
            AlignDevicesHook(execution_device="cpu", io_same_device=True, place_submodules=True),
        )

    gpu_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.is_cuda)
    cpu_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.device.type == "cpu")
    print(
        f"[gemma4-cpu-gpu] Device split: {gpu} {gpu_bytes / 1024**3:.2f} GiB "
        f"+ CPU {cpu_bytes / 1024**3:.2f} GiB"
    )
    print(f"[gemma4-cpu-gpu] Dense model loaded with {len(cpu_modules)} resident CPU modules")
    return model


def load_model(model_class: Any, name: str, **kwargs: Any) -> PreTrainedModel:
    if kwargs.get("device_map") != CPU_GPU_DEVICE_MAP:
        return model_class.from_pretrained(name, **kwargs)

    if not torch.cuda.is_available():
        raise ValueError(f"{CPU_GPU_DEVICE_MAP} requires a CUDA device.")
    if kwargs.get("quantization_config") is not None:
        raise ValueError(f"{CPU_GPU_DEVICE_MAP} requires an unquantized checkpoint.")

    config = AutoConfig.from_pretrained(
        name,
        revision=kwargs.get("revision"),
        trust_remote_code=kwargs.get("trust_remote_code"),
    )
    text_config = config.get_text_config()

    if text_config.model_type != "gemma4_text" or getattr(config, "quantization_config", None):
        raise ValueError(f"{CPU_GPU_DEVICE_MAP} supports unquantized Gemma 4 models.")
    if not text_config.enable_moe_block:
        return _load_dense_model(model_class, name, config, **kwargs)

    # === MoE path: existing expert-on-CPU strategy ===
    prefix = (
        "model.language_model.layers" if config.model_type == "gemma4" else "model.layers"
    )
    layer_paths = [f"{prefix}.{i}" for i in range(text_config.num_hidden_layers)]
    # A parent-level CUDA entry would make Accelerate move that entire subtree,
    # including the CPU experts. Build a disjoint map using the official topology.
    with init_empty_weights():
        layout = model_class.from_config(
            config, trust_remote_code=kwargs.get("trust_remote_code")
        )
    kwargs["device_map"] = _expert_device_map(
        layout, [f"{path}.experts" for path in layer_paths]
    )
    del layout
    kwargs["config"] = config
    # Use the native PyTorch implementations on both devices.
    kwargs["use_kernels"] = False
    kwargs["experts_implementation"] = "eager"
    model = model_class.from_pretrained(name, **kwargs)
    layers = [model.get_submodule(path) for path in layer_paths]
    _keep_experts_on_cpu(model, layers)

    shared_stream = torch.cuda.Stream(device=0)
    for layer in layers:
        layer.forward = partial(_parallel_decoder_forward, layer, shared_stream)

    # Route the CPU experts through torch._grouped_mm instead of the per-expert
    # Python loop. Measured on 16 cores: ~2.5x faster at batch 32, ~6x at
    # batch 128; 8 intra-op threads measured fastest (over-subscription hurts
    # the small per-group GEMMs). Falls back to the eager loop when the kernel
    # is unavailable. Numerically equivalent to eager within bf16 rounding.
    torch.set_num_threads(min(8, torch.get_num_threads()))
    grouped_ok = False
    if hasattr(torch, "_grouped_mm"):
        try:
            probe_in = torch.zeros(1, 4, dtype=torch.bfloat16)
            probe_w = torch.zeros(1, 4, 4, dtype=torch.bfloat16)
            torch._grouped_mm(probe_in, probe_w, offs=torch.tensor([1], dtype=torch.int32))
            grouped_ok = True
        except Exception:
            grouped_ok = False
    if grouped_ok:
        for layer in layers:
            layer.experts.forward = partial(_grouped_experts_forward, layer.experts)
        print("[gemma4-cpu-gpu] Grouped-mm expert routing installed (torch._grouped_mm)")
    else:
        print("[gemma4-cpu-gpu] WARNING: torch._grouped_mm unavailable; keeping eager expert loop")

    # Diagnostic: report the realized device split so placement can be verified.
    gpu_gib = sum(p.numel() * p.element_size() for p in model.parameters() if p.device.type == "cuda") / 1024**3
    cpu_gib = sum(p.numel() * p.element_size() for p in model.parameters() if p.device.type == "cpu") / 1024**3
    print(f"[gemma4-cpu-gpu] Device split: cuda:0 {gpu_gib:.2f} GiB + CPU {cpu_gib:.2f} GiB (total {gpu_gib + cpu_gib:.2f} GiB)")
    print("[gemma4-cpu-gpu] Routed experts on CPU; attention, shared MLP and embeddings on cuda:0")
    print(f"[gemma4-cpu-gpu] Parallel FFN forward installed on {len(layers)} decoder layers")
    return model
