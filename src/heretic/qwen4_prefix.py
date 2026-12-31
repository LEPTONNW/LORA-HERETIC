# SPDX-License-Identifier: AGPL-3.0-or-later
"""One exact, process-local Qwen4 BF16 prefix for repeated first-token KL passes."""

from dataclasses import dataclass

import torch

from .memory_tiers import try_buffer


def _zero_prefix(stream):
    """Inspect live CPU factors once per KL pass, independent of the chosen plan."""
    if (stream.net.training or stream.text.training or stream.trial_engine is not None
            or not stream.projections or stream.dtype != torch.bfloat16
            or torch.is_autocast_enabled(stream.device.type)):
        return 0
    # LayerStream.bind_adapters installs exactly one bias-free A/B pair per
    # target. Do not assume a disabled, merged or otherwise modified PEFT model
    # is interchangeable with an enabled, zeroed Trial.
    bound = set()
    for projection in stream.projections.values():
        if (projection.training or projection.disable_adapters or projection.merged
                or list(projection.active_adapters) != ["default"]
                or projection.scaling.get("default") != 1.0
                or getattr(projection, "use_dora", {}).get("default", False)
                or "default" in getattr(projection, "lora_variant", {})):
            return 0
        bound.update((projection.lora_A["default"], projection.lora_B["default"]))
    for index, group in enumerate(stream.layers):
        if group.depth or len(group.adapters) != 4:
            return 0
        for adapter in group.adapters:
            t = adapter.weight.detach()
            if (adapter not in bound or adapter.bias is not None or t.device.type != "cpu"
                    or t.dtype != torch.float32 or not t.is_contiguous()
                    or t.view(torch.uint8).numpy().any()):
                return index
    # Always run the last block with the current finalizer.
    return max(0, len(stream.layers) - 1)


def _key(stream, batches):
    # Include the batch boundaries, padding and masks. These also determine
    # positions and PLE inputs in forward_layer. Do not key on prompt identity.
    inputs = []
    for batch in batches:
        for name in ("input_ids", "attention_mask"):
            t = batch[name]
            if t.device.type != "cpu":
                return None
            inputs.append((t.shape, t.dtype, t.stride(), t.contiguous().numpy().tobytes()))
    # text_weights() can temporarily replace the checkpoint under the same
    # LayerStream. Never use or publish an export/review snapshot.
    original = {id(entry) for entry in stream.store.entries.values()}
    for group in (stream.embedding, *stream.layers):
        if any(id(entry) not in original for *_, entry in group.weights):
            return None
    rotary = stream.text.rotary_emb
    if "dynamic" in rotary.rope_type or rotary.rope_type == "longrope":
        return None
    return (stream.store.signature, stream.device, rotary, tuple(inputs))


@dataclass
class KLPrefix:
    depth: int
    key: tuple
    values: tuple = ()
    nbytes: int = 0

    @classmethod
    def begin(cls, stream, batches, allowance):
        # Unpublish until the *whole* pass finishes. Exceptions, retries with
        # smaller batches and incomplete captures can never expose a stale cut.
        old = getattr(stream, "_kl_prefix", None)
        stream._kl_prefix = None
        if not allowance or stream.cache.safe_mode or stream.cache.ram_room() <= 0:
            return None
        depth = _zero_prefix(stream)
        if not depth:
            return None
        key = _key(stream, batches)
        if key is None:
            return None
        # Avoid permanently caching just one or two early layers if a later
        # Trial returns to a much longer unchanged prefix.
        if (old is not None and old.key == key and old.depth <= depth <= 2 * old.depth
                and old.nbytes <= allowance // 2 and len(old.values) == len(batches)):
            return old
        return cls(depth, key)

    def capture(self, states, allowance):
        # Leave at least half the activation budget to the rolling pass. Never
        # read the scratch file or allocate extra CUDA space for this cache.
        if states.file is not None or len(states.locations) * 2 != len(self.key[-1]):
            return
        tensors = [states.locations[i] for i in range(len(states.locations))]
        if not all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in tensors):
            return
        size = sum(t.nbytes for t in tensors)
        if size > min(allowance // 2, 256 * 2**20, states.cache.ram_room()):
            return
        # Always own a copy. The existing RAM/VRAM tensors are overwritten by
        # the next decoder layer, including on CPU-only test runs.
        saved = try_buffer(lambda: tuple(t.detach().to("cpu", copy=True) for t in tensors))
        if saved is not None:
            self.values, self.nbytes = saved, size
