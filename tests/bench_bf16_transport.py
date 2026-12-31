# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in synthetic Qwen4 RAM-to-CUDA benchmark. Never opens a checkpoint."""
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace as NS

import torch

from heretic import bf16_codec, qwen4_experts
from heretic.layer_stream import Entry
from heretic.qwen4_dispatch import dispatcher
from heretic.qwen4_schedule import GpuSchedule
from heretic.qwen4_staging import TripleTransfers


@torch.inference_mode()
def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select a single test GPU via CUDA_VISIBLE_DEVICES.")
    device = torch.device("cuda:0")
    print(torch.cuda.get_device_name(device))
    if not dispatcher() or not bf16_codec.enabled() or not bf16_codec._native() or not bf16_codec._decoder(device):
        raise RuntimeError("Native expert dispatcher and lossless CUDA codec required.")
    rng = torch.Generator().manual_seed(1234)
    n, width, mid, top_k = 24, 2048, 512, 8
    cache = NS(device=device, safe_mode=False, file_bytes=0, ram={}, gpu={},
               config=NS(vram_limit_mib=None, ram_limit_mib=None), block_reserve=0)
    pool = qwen4_experts.ExpertPool(cache)
    pool.dispatch = dispatcher()
    up, down = (n, 2*mid, width), (n, width, mid)
    original = NS(gate_up_proj=NS(shape=up), down_proj=NS(shape=down), act_fn=torch.nn.functional.silu)
    entries = {name: Entry(Path(name), 0, torch.Size(shape).numel()*2, shape, "BF16")
               for name, shape in (("x.gate_up_proj", up), ("x.down_proj", down))}
    layer = qwen4_experts.PagedExperts(original, entries, "x", pool)
    layer._rank = lambda active: None  # keep exactly the same rows in RAM
    ring = pool.transfers = TripleTransfers(device, layer.size, 12, workers=3)
    ring._adapt = lambda: None
    raw = torch.randn(n, layer.size, generator=rng, dtype=torch.bfloat16)
    ids = list(range(n))
    sources = [dict(zip(layer.pages, raw, strict=True))]
    begin = perf_counter()
    sources.append(dict(zip(layer.pages, map(bf16_codec.pack_host, raw), strict=True)))
    pack_ms = (perf_counter()-begin)*1000/n
    packed = sum(p.nbytes for p in sources[1].values())
    print(f"{n} pages · {raw.nbytes:,} to {packed:,} bytes · initial pack {pack_ms:.2f} ms/page")
    x = .01*torch.randn(8, width, generator=rng).bfloat16().to(device)
    scales = torch.randn(8, top_k, generator=rng).softmax(-1).bfloat16().to(device)
    routes = torch.arange(8*top_k, device=device).view(8, top_k) % n

    def run(which, rows, check=False):
        cache.ram = sources[which]
        if rows:
            return layer(x[:rows], routes[:rows], scales[:rows])
        with ExitStack() as stack:
            values = []
            for window in layer._fetch(ids, {}, stack):
                if check:
                    values.extend(p.clone() for p in window)
            if check:
                return torch.stack(values)

    try:
        for rows in (0, 3, 8):
            pool.schedule = GpuSchedule(device, n, rows, top_k, layer) if rows else None
            if rows and not pool.schedule.cold:
                raise RuntimeError("CUDA Graph unavailable")
            before = run(0, rows, True)
            after = run(1, rows, True)
            if not torch.equal(before.view(torch.int16), after.view(torch.int16)):
                raise AssertionError("Expert output changed")
            if not rows and not torch.equal(before.cpu().view(torch.int16), raw.view(torch.int16)):
                raise AssertionError("Staged BF16 bits changed")
            del before, after
            times = [[], []]
            for i in range(13):
                for j in ((0, 1) if i%2 == 0 else (1, 0)):
                    torch.cuda.synchronize(device)
                    start = perf_counter()
                    for _ in range(5):
                        run(j, rows)
                    torch.cuda.synchronize(device)
                    times[j].append(1000*(perf_counter()-start)/5)
            a, b = [median(series[2:]) for series in times]
            label = f"Graph {rows} x {top_k}" if rows else "Transfer"
            print(f"{label} · bit exact · {a:.3f} to {b:.3f} ms · time change {(b/a-1)*100:+.2f}%")
    finally:
        ring.executor.shutdown()
    if cache.file_bytes:
        raise AssertionError("Unexpected file read")


if __name__ == "__main__":
    main()
