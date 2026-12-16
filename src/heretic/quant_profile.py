# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure joint refinement on original BF16 layers. No export or cache retirement."""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace

import torch

from . import quantization as q
from .quant_block import NAMES, VALID, Packed, Streams, run_layer, windows


@torch.no_grad()
def _pack(w, fmt):
    """Use the normal raw GGML initializer. Only the subsequent block pass is timed."""
    import dense31 as d
    import iq31

    kind = d.gguf.GGMLQuantizationType[fmt]
    width, size = d.gguf.GGML_QUANT_SIZES[kind]
    h = torch.ones(w.shape[1], device=d.dev)
    tiles = []
    for tile in w.split(128):
        x = tile.to(device=d.dev, dtype=torch.float32).contiguous()
        if fmt in ("IQ2_S", "IQ3_S"):
            bits = 2 if fmt == "IQ2_S" else 3
            base, delta, codes, scales, sub = iq31.initial(x, h, bits)
            raw = iq31.iqbytes(bits, codes, scales, sub, torch.zeros(len(codes), device=d.dev))
            del base, delta
        else:
            _, raw, _ = iq31.cand(x, h, None, kind)
        tiles.append(raw.cpu())
    data = torch.cat(tiles).numpy().reshape(len(w), w.shape[1]//width, size)
    return Packed(data, kind, tuple(w.shape), width)


def _inputs(config, plan):
    import dense31 as d
    from capture_dense31 import _batch, Tokenizer

    tokenizer = Tokenizer.from_file(str(d.cfg/"tokenizer.json"))
    train, valid = _batch(tokenizer, False), _batch(tokenizer, True)
    ids, pos, seg, indices = windows(train[0], valid[0], torch.cat([train[2], valid[2]]),
                                     torch.cat([train[1], valid[1]]))
    # Only the unique token rows need to be quantized for this measurement.
    key = d.pre + "embed_tokens.weight"
    unique, inverse = torch.unique(ids, return_inverse=True)
    matrix = d.read(key, "cpu")[unique]
    quant = _pack(matrix, plan[key]).decode().to(d.bf)
    scale = torch.tensor(config.hidden_size**.5, dtype=d.bf)
    return Streams(matrix[inverse]*scale, quant[inverse]*scale, pos, seg, len(ids)-VALID), indices


def profile(count, profile_name, compare):
    from .layer_stream import Checkpoint
    from .quant_search import MODES

    model = q.MODEL
    ck = Checkpoint(model)
    work = q.work_dir(ck.signature)
    if (work.resolve() != work or not (work/"sensitivity.json").is_file()
            or json.loads((work/"capture.json").read_bytes())["signature"] != ck.signature):
        raise ValueError("Run GSQ sensitivity on models first")
    os.environ.update(HERETIC_GSQ_INPUT=str(model), HERETIC_GSQ_WORK=str(work),
                      HERETIC_GSQ_WIDE="1", HERETIC_GSQ_ALIGNED="1", HERETIC_GSQ_ADAPTIVE="1",
                      HERETIC_GSQ_FAST_COMPARE="1",
                      HERETIC_GSQ_SIGNATURE=ck.signature, HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HERETIC_CHAT_SOURCE=str(q.QUANT_TOOLS/"llama.cpp-b12977"))
    sys.path.insert(0, str(q.TOOLS))
    import dense31 as d
    import allocate31
    from capture_dense31 import Gemma4TextConfig

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one RTX device for the VRAM probe")
    device = torch.device(d.dev)
    config = Gemma4TextConfig(**json.loads((model/"config.json").read_bytes())["text_config"])
    config._attn_implementation = "eager"
    if not 1 <= count <= config.num_hidden_layers:
        raise ValueError("Invalid layer count")
    # This search returns its layout in memory and never rewrites a cached plan.
    opts = dict(records=allocate31.R, weights=[1.]*len(allocate31.R), round_no=0,
                steps=MODES["high"]["iterations"], expired=lambda: False)
    layout = allocate31.solve(profile_name, q.TARGETS[profile_name], search=opts)["best"]
    plan = layout["plan"]
    rows, indices = _inputs(config, plan)
    report = dict(source="models", signature=ck.signature, device=torch.cuda.get_device_name(device),
                  scope="joint pass only", initialization="raw GGML, unit importance, in-memory RCO",
                  profile=profile_name, bpw=layout["payload_bpw"], windows=indices,
                  tokens_per_window=rows.positions.shape[1], layers=[])
    safe = False
    for i in range(count):
        state = d.layerweights(i, "cpu")
        keys = d.paths(i)
        packed = {k: _pack(state[v], plan[keys[v]]) for k, v in NAMES.items() if v in state}
        before = replace(rows)
        _, info = run_layer(config, i, state, packed, rows, device, safe=safe)
        safe |= any(a["oom"] for a in info["attempts"])
        if compare and info["attempts"][-1]["parts"] == 1 and info["attempts"][-1]["device"] != "cpu":
            # Identical inputs. The forced comparison never advances the live stream.
            _, split = run_layer(config, i, state, packed, before, device, force_split=True)
            info["forced_split"] = split
        report["layers"].append(info)
        del state, packed, before
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--profile", choices=q.RCO, required=True)
    parser.add_argument("--compare-split", action="store_true")
    args = parser.parse_args()
    with q.lease():
        result = profile(args.layers, args.profile, args.compare_split)
    print(json.dumps(result, allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    main()
