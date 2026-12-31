# SPDX-License-Identifier: AGPL-3.0-or-later
"""Layer-major BF16 calibration and full first-token evaluation."""

import time
from collections import defaultdict
from contextlib import ExitStack
from tempfile import TemporaryFile

import torch
from transformers.cache_utils import KVSharingDict
from transformers.masking_utils import create_masks_for_generate

from .layer_cache import MIB, is_oom
from .memory_tiers import try_buffer
from .system import empty_cache
from .tui_bridge import send
from .utils import batchify, print


class _HiddenStates:
    """One rolling set of hidden states in spare VRAM, then RAM, then scratch."""

    def __init__(self, limit, directory, stack, cache):
        self.cache = cache
        self.remaining = min(limit, max(0, cache.ram_room()))
        self.gpu_bytes = self.host_bytes = 0
        self.gpu_enabled = cache.device.type == "cuda"
        self.directory = directory
        self.stack = stack
        self.file = None
        self.locations = {}
        self.prefix = ()

    def _keep(self, x):
        # Recheck after loading the embedding. Preserve space for the next
        # decoder layer, LoRA fitting, masks and the tied output projection.
        if self.gpu_enabled and x.device.type == "cuda":
            room = self.cache.spare_vram(activations=self.gpu_bytes)
            if room >= x.nbytes:
                # Own the storage even if the caller handed us a view.
                saved = try_buffer(lambda: x.clone(memory_format=torch.contiguous_format))
                if saved is not None:
                    self.gpu_bytes += x.nbytes
                    return saved
                self.gpu_enabled = False
        if x.nbytes <= min(self.remaining, self.cache.ram_room()):
            saved = try_buffer(lambda: x.contiguous().cpu())
            if saved is not None:
                self.remaining -= x.nbytes
                self.host_bytes += x.nbytes
                return saved
            self.remaining = 0
        return None

    def report(self):
        disk = self.file.tell() if self.file is not None else 0
        print(f"* Layer states: VRAM {self.gpu_bytes/MIB:.1f} MiB, "
              f"RAM {self.host_bytes/MIB:.1f} MiB, SSD {disk/MIB:.1f} MiB")

    def put(self, i, value):
        x = value.detach()
        if i not in self.locations:
            saved = self._keep(x)
            if saved is not None:
                self.locations[i] = saved
                return
            if self.file is None:
                self.file = self.stack.enter_context(TemporaryFile(dir=self.directory))
            self.file.seek(0, 2)
            self.locations[i] = (self.file.tell(), x.shape, x.dtype)
        dest = self.locations[i]
        if isinstance(dest, torch.Tensor):
            if x.shape != dest.shape or x.dtype != dest.dtype:
                raise ValueError("The decoder changed the activation shape or dtype.")
            dest.copy_(x)
        else:
            pos, shape, dtype = dest
            if x.shape != shape or x.dtype != dtype:
                raise ValueError("The decoder changed the activation shape or dtype.")
            x = x.contiguous().cpu()
            self.file.seek(pos)
            if self.file.write(memoryview(x.view(torch.uint8).numpy()).cast("B")) != x.nbytes:
                raise OSError("Short write of decoder hidden states.")

    def get(self, i, device):
        if self.prefix and i not in self.locations:
            # Only the first live layer reads this immutable seed. Its output
            # goes into a fresh rolling slot, never back into the prefix.
            return self.prefix[i].to(device, copy=True)
        item = self.locations[i]
        if isinstance(item, torch.Tensor):
            return item.to(device)
        pos, shape, dtype = item
        x = torch.empty(shape, dtype=dtype, device="cpu")
        self.file.seek(pos)
        if self.file.readinto(memoryview(x.view(torch.uint8).numpy()).cast("B")) != x.nbytes:
            raise EOFError("Short read of decoder hidden states.")
        return x.to(device)


def _embed(stream, ids):
    hidden = stream.text.embed_tokens(ids)
    if getattr(stream, "qwen4", False):
        hidden = hidden.repeat(1, 1, stream.text.config.hc_count)
    return hidden


def _capture(model, index, batches, states, collect, *, final_tokens=None, diagnostics=None):
    stream = model.layer_stream
    text = stream.text
    layer_type = text.config.layer_types[index]
    layer = text.layers[index]
    pairs = defaultdict(list)

    def hook(key):
        def record(module, inputs, outputs):
            def last(x):
                # Qwen4 flattens the shared expert input to (batch * sequence, width).
                if x.ndim == 2 and x.shape[0] == mask.numel():
                    x = x.reshape(*mask.shape, -1)
                if x.ndim != 3 or x.shape[:2] != mask.shape:
                    raise ValueError(f"Unexpected projection shape {x.shape} at layer {index}, {key}")
                return x[:, -1].detach().cpu()

            pairs[key].append((
                last(inputs[0]), last(outputs),
            ))
        return record

    with ExitStack() as hooks:
        if diagnostics is not None and getattr(stream, "qwen4", False):
            def routes(module, args, result):
                ids = result[2]
                if ids.ndim != 2 or ids.shape[0] != mask.numel():
                    raise ValueError("Unexpected Qwen4 router output")
                diagnostics["routes"].append(ids.reshape(*mask.shape, -1)[:, -1].detach().cpu())
            hooks.callback(layer.mlp.gate.register_forward_hook(routes).remove)
        if getattr(stream, "paged_experts", None):
            hooks.enter_context(stream.paged_experts[index].reuse())
        if final_tokens is not None:
            hooks.enter_context(stream.norm.active())
        if collect:
            for component, modules in model.get_layer_modules(index).items():
                for j, mod in enumerate(modules):
                    hooks.callback(mod.register_forward_hook(hook((component, j))).remove)
        for i, batch in enumerate(batches):
            x = states.get(i, stream.device)
            mask = batch["attention_mask"].to(stream.device)
            positions = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 0)
            if getattr(stream, "qwen4", False):
                from .qwen4_stream import forward_layer

                y = forward_layer(text, layer, x, batch, mask, positions)
            else:
                masks = create_masks_for_generate(
                    config=text.config, inputs_embeds=x, attention_mask=mask,
                    cache=None, position_ids=positions,
                )
                y = layer(
                    x, position_embeddings=text.rotary_emb(x, positions, layer_type),
                    attention_mask=masks[layer_type], position_ids=positions,
                    cache=None, shared_kv_states=KVSharingDict(),
                )
                del masks
            del x
            if not torch.isfinite(y[:, -1]).all():
                raise ValueError(f"Non-finite decoder states at layer {index}.")
            if diagnostics is not None:
                diagnostics["hidden"].append(y[:, -1].detach().to("cpu", copy=True))
            if final_tokens is None:
                states.put(i, y)
            else:
                # Keep every position through the final decoder and RMSNorm.
                # Left padding puts the next-token prediction at the last position.
                finalizer = text.hyper_connection_mixer if getattr(stream, "qwen4", False) else text.norm
                final_tokens.append(finalizer(y)[:, -1:, :].contiguous().cpu())
            del y
    result = {}
    for (component, j), pieces in pairs.items():
        if len(pieces) != len(batches):
            raise ValueError(f"Missing projection samples at layer {index}: {component}")
        result.setdefault(component, {})[j] = (
            torch.cat([pair[0] for pair in pieces]), torch.cat([pair[1] for pair in pieces])
        )
    return result


def _logits_pass(model, prompts, batch_size):
    stream = model.layer_stream
    cache = stream.cache
    started = time.monotonic()
    batches = [model.encode_prompts(batch) for batch in batchify(prompts, batch_size)]
    count = len(stream.layers)
    print(f"* BF16 KL: {len(prompts)} prompts in {len(batches)} batches, {count} layers.")
    cache.file_bytes = 0
    cache.check_host_pressure()
    final_tokens = []
    allowance = cache.config.kl_activation_ram_mib * 2**20
    prefix = None
    if getattr(stream, "qwen4", False):
        from .qwen4_prefix import KLPrefix

        prefix = KLPrefix.begin(stream, batches, allowance)
    start = prefix.depth if prefix is not None and prefix.values else 0
    with ExitStack() as stack:
        budget = allowance - (prefix.nbytes if start else 0)
        states = _HiddenStates(budget, model.settings.study_checkpoint_dir, stack, cache)
        if start:
            states.prefix = prefix.values
            print(f"* BF16 KL: reusing {start}/{count} unchanged layers "
                  f"({prefix.nbytes/MIB:.1f} MiB RAM).")
        else:
            with stream.embedding.active():
                for i, batch in enumerate(batches):
                    ids = batch["input_ids"].to(stream.device)
                    if stream.net.config.model_type == "gemma4":
                        # Match Gemma4Model.forward for the multimodal checkpoint.
                        image, video, audio = stream.net.model.get_placeholder_mask(ids, None)
                        ids = torch.where(image | video | audio, stream.text.config.pad_token_id, ids)
                    states.put(i, _embed(stream, ids))
            states.report()

        for index in range(start, count):
            group = stream.layers[index]
            cache.check_host_pressure()
            # The lease includes this trial's live LoRA weights, when present.
            with group.active():
                _capture(
                    model, index, batches, states, collect=False,
                    final_tokens=final_tokens if index + 1 == count else None,
                )
            if prefix is not None and index + 1 == prefix.depth:
                prefix.capture(states, allowance)
            send("phase", text=f"BF16 KL 평가   {index + 1}/{count} 층   ·   {len(prompts)}문항")
            if (index + 1) % 10 == 0 or index + 1 == count:
                print(f"* BF16 KL layer {index + 1}/{count} ({time.monotonic() - started:.1f}s)")
    del states

    # Load the tied head only after the last decoder block has been released.
    # Match Gemma 4 softcapping before generate() converts raw logits to FP32.
    cache.check_host_pressure()
    cap = getattr(stream.text.config, "final_logit_softcapping", None)
    parts = []
    with stream.head.active():
        for last in final_tokens:
            logits = stream.net.lm_head(last.to(stream.device))
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
            logits = logits[:, -1].float()
            parts.append(logits.cpu() if model.settings.offload_outputs_to_cpu else logits)
    result = torch.cat(parts, dim=0)
    if result.shape != (len(prompts), stream.text.config.vocab_size):
        raise ValueError(f"Unexpected first-token logits shape: {result.shape}")
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite first-token logits during BF16 KL evaluation.")
    if prefix is not None and prefix.values and cache.ram_room() >= 0:
        stream._kl_prefix = prefix
        if not start:
            print(f"* BF16 KL: cached {prefix.depth}/{count} unchanged layers "
                  f"({prefix.nbytes/MIB:.1f} MiB RAM).")
    print(f"* BF16 KL logits ready in {time.monotonic() - started:.1f}s, "
          f"weight file reads {cache.file_bytes / 2**30:.3f} GiB.")
    return result


@torch.no_grad()
def layerwise_logits(model, prompts):
    """Evaluate all prompts in order, acquiring each decoder block once per pass."""
    size = min(model.settings.batch_size, len(prompts))
    if size < 1:
        raise ValueError("First-token evaluation requires prompts and a positive batch size.")
    cache = model.layer_stream.cache
    while True:
        try:
            result = _logits_pass(model, prompts, size)
        except (MemoryError, RuntimeError, OSError) as error:
            if not is_oom(error):
                raise
        else:
            if model.settings.offload_outputs_to_cpu:
                empty_cache()
            return result
        # A partial pass can contain different layer indices in different slots.
        # Its file and traceback are gone here. Never reuse those states.
        engine = model.layer_stream.trial_engine
        if engine is not None and not cache.safe_mode:
            engine.reload_safe("BF16 KL")
        elif not cache.recover("BF16 KL") and size == 1:
            raise MemoryError("BF16 KL exhausted memory at batch size 1.")
        size = max(1, size // 2)
        print(f"* Restarting BF16 KL with batch size {size}.")


@torch.no_grad()
def scan_layers(model, prompts, config, directory, pending, fit):
    """Run the unmodified backbone once, fitting after each block's forward."""
    stream = model.layer_stream
    if not pending:
        return
    batch_size = min(model.settings.batch_size, config.calibration_batch_size)
    batches = [model.encode_prompts(batch) for batch in batchify(prompts, batch_size)]
    with ExitStack() as stack:
        allowance = config.activation_ram_mib * 2**20
        states = _HiddenStates(allowance, directory, stack, stream.cache)
        with stream.embedding.active():
            for i, batch in enumerate(batches):
                ids = batch["input_ids"].to(stream.device)
                states.put(i, _embed(stream, ids))
        states.report()

        # A process started before the cache was added can import this
        # modifier lazily, after finishing its original batch search.
        cache = getattr(stream, "cache", None)
        last = max(pending)
        for i in range(last + 1):
            if cache is not None:
                cache.check_host_pressure()
            print(f"* Calibration layer {i}/{len(stream.layers) - 1}")
            with stream.layers[i].active():
                # Each layer starts with zero LoRA. Only its baseline output
                # advances to the next layer, independently of candidate order.
                pairs = _capture(model, i, batches, states, i in pending)
                if i in pending:
                    fit(i, pairs)
                del pairs
