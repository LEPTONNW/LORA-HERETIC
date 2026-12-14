# SPDX-License-Identifier: AGPL-3.0-or-later

from threading import Lock

import torch
from torch import Tensor
from torch.nn import functional as F


class _WeightSlot:
    def __init__(self, elements: int, device: torch.device):
        self.host = torch.empty(elements, dtype=torch.bfloat16, pin_memory=True)
        self.device = torch.empty(elements, dtype=torch.bfloat16, device=device)
        self.copy_ready = torch.cuda.Event()
        self.kernel_done = torch.cuda.Event()
        self.projection: int | None = None


class Bf16WeightStreamer:
    """Stream resident CPU projection weights through two reusable CUDA buffers."""

    def __init__(self, weights: list[Tensor], device: torch.device):
        self.weights = weights
        self.flat_weights = [weight.detach().view(-1) for weight in weights]
        self.device = device
        elements = max(weight.numel() for weight in weights)
        self.slots = [_WeightSlot(elements, device), _WeightSlot(elements, device)]
        self.copy_stream = torch.cuda.Stream(device=device)
        self.copy_stream.wait_stream(torch.cuda.current_stream(device))
        for slot in self.slots:
            slot.device.record_stream(self.copy_stream)
        self.lock = Lock()
        self.buffer_bytes = 2 * elements * weights[0].element_size()

    def _stage(self, projection: int) -> _WeightSlot:
        slot = self.slots[projection % len(self.slots)]
        if slot.projection == projection:
            return slot

        if slot.projection is not None:
            # The host must not overwrite a pinned buffer still being read by DMA.
            slot.copy_ready.synchronize()
        source = self.flat_weights[projection]
        pinned = slot.host[:source.numel()]
        pinned.copy_(source)

        with torch.cuda.stream(self.copy_stream):
            # Reuse device storage only after the prior linear kernel has read it.
            self.copy_stream.wait_event(slot.kernel_done)
            slot.device[:source.numel()].copy_(pinned, non_blocking=True)
            slot.copy_ready.record(self.copy_stream)
        slot.projection = projection
        return slot

    def linear(self, projection: int, input: Tensor) -> Tensor:
        weight = self.weights[projection]
        if input.device != self.device or torch.is_grad_enabled():
            # Autograd may save a weight for backward, beyond the lifetime of a slot.
            return F.linear(input.to("cpu"), weight).to(input.device)

        with self.lock:
            slot = self._stage(projection)
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(slot.copy_ready)
            stream.wait_event(slot.kernel_done)
            slot.device.record_stream(stream)
            staged = slot.device[:weight.numel()].view(weight.shape)
            try:
                output = F.linear(input, staged)
            finally:
                slot.kernel_done.record(stream)

            if projection + 1 < len(self.weights):
                self._stage(projection + 1)
            return output
