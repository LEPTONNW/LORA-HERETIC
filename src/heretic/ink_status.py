# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only status stream for Ink. Never load the model or open the journal for writing."""

import hashlib
import json
import math
import struct
import sys
import time
import tomllib
from dataclasses import asdict
from functools import lru_cache

from .project_paths import MODEL, ROOT, STAGED, PROJECT_ID, active_journal, missing_model_file
from .qwen4_runtime import display_cache_policy
from .quantization import PROFILES, TARGETS, RCO, sources, models
from .quant_budget import MANUAL_LIMITS, MODELSIZE
from .tui_status import Hardware, Snapshot, in_use, model_label
from .original_chat import original_model


def _history_references(journal, snap):
    """Display notes only. Never add a synthetic observation to the Optuna study."""
    from .reference_export import supported

    if not (snap.run_id and snap.layer_model and snap.finished):
        return []
    folder = journal.parent / "references"
    if not folder.is_dir() or folder.resolve() != folder:
        return []
    used = {i for i, _, _ in snap.scores}
    refs = []
    for path in folder.glob("Trial-*.json"):
        try:
            if path.resolve() != path or path.stat().st_size > 64 * 1024:
                continue
            data = path.read_bytes()
            item = json.loads(data)
            if not isinstance(item, dict) or item.get("kind") != "manual-reference":
                continue
            number = item.get("trial")
            if (type(number) is not int or number <= 0 or number in used
                    or item.get("run_id") != snap.run_id or item.get("layer_model") != snap.layer_model
                    or item.get("precision") != snap.precision or item.get("evaluated") is not False):
                continue
            title, notes = item["title"], item["notes"]
            if (not isinstance(notes, list) or not 1 <= len(notes) <= 6
                    or not all(isinstance(s, str) and s.isprintable() and len(s) <= 100
                               for s in [title, *notes])):
                continue
            ref = dict(trial=number, title=title, notes=notes)
            if path.name == f"Trial-{number}.json" and supported(item):
                ref["exportHash"] = hashlib.sha256(data).hexdigest()
                if number == 102 and item.get("source", {}).get("oathburn_version"):
                    ref["localARA"] = True
            refs.append(ref)
            used.add(number)
        except (OSError, ValueError, KeyError):
            continue
    return sorted(refs, key=lambda r: r["trial"])


@lru_cache(maxsize=32)
def _payload_estimate(path, stamp):
    """Estimate payload from local safetensors shapes without loading any weights."""
    if path.name.endswith(".index.json"):
        if path.stat().st_size > 64 * 1024**2:
            raise ValueError("Large checkpoint index")
        files = {path.parent / name for name in json.loads(path.read_bytes())["weight_map"].values()}
    else:
        files = {path}
    body = external = 0
    for shard in files:
        if (shard.parent != path.parent or shard.suffix != ".safetensors" or shard.resolve() != shard):
            raise ValueError("Invalid shard path")
        with shard.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            if not 0 < size <= 100_000_000:
                raise ValueError("Invalid tensor header")
            header = json.loads(f.read(size))
        for key, record in header.items():
            if key == "__metadata__" or key.startswith(("vision_tower.", "model.visual.", "model.vision_tower.")):
                continue
            shape = record["shape"]
            if any(type(n) is not int or n <= 0 for n in shape):
                raise ValueError("Invalid tensor shape")
            count = math.prod(shape)
            if "ngram" in key or "per_layer_token_embd" in key:
                # The portable exporter accounts for these Q8_0 tables outside the BPW budget.
                external += count * 34/32 if len(shape) >= 2 and shape[-1] % 32 == 0 else (
                    record["data_offsets"][1] - record["data_offsets"][0])
            else:
                body += count
    if not 0 < body < 2**60 or not 0 <= external < 2**60:
        raise ValueError("Invalid model size")
    return body / 8 / 2**30, external / 2**30


def _sources():
    items = sources()
    for item in items:
        if not item.get("portable"):
            continue
        folder = ROOT / item["folder"]
        item["ara"] = (folder / "layerwise-ara.json").is_file()
        try:
            path = folder / "model.safetensors.index.json"
            if not path.is_file():
                path = folder / "model.safetensors"
            if path.resolve() != path:
                continue
            stat = path.stat()
            item["gibPerBpw"], item["fixedGiB"] = _payload_estimate(path, (stat.st_mtime_ns, stat.st_size))
        except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError, struct.error):
            # A partially transferred checkpoint has no reliable estimate.
            continue
    return items


def _catalog():
    for item, _, meta in models():
        quality = meta.get("quality") or {}
        metrics = quality.get("metrics") or {}
        if item.get("portable"):
            kl = metrics.get("kl_divergence")
            item["noKL"] = not (type(kl) in (int, float) and math.isfinite(kl) and kl >= 0)
        if item.get("nvfp4Refinable"):
            from .qwen4_nvfp4 import refine_estimates
            size = meta.get("safetensors_bytes")
            if type(size) is int and size > 0:
                item["refineBytes"] = refine_estimates(size)
            alpaca = quality.get("harmless_alpaca")
            if (isinstance(alpaca, dict) and alpaca.get("dataset") == "mlabonne/harmless_alpaca"
                    and alpaca.get("split") == "test[:100]" and alpaca.get("positions") == 100
                    and type(alpaca.get("top1_matches")) is int and 0 <= alpaca["top1_matches"] <= 100
                    and type(alpaca.get("kl_divergence")) in (int, float)
                    and math.isfinite(alpaca["kl_divergence"]) and alpaca["kl_divergence"] >= 0):
                item["lastAlpaca"] = dict(kl=alpaca["kl_divergence"], matches=alpaca["top1_matches"])
        if item.get("nvfp4Refinable") or (
                item["profile"] in RCO and str(item.get("source", "")).split("/")[0] == "output"):
            layers = quality.get("layers", [])
            if (isinstance(layers, list) and layers
                    and all(isinstance(row, dict) and isinstance(row.get("hidden_state_nmse"), (float,int))
                            for row in layers)):
                item["lastScores"] = dict(kl=metrics.get("kl_divergence"), top1=metrics.get("top1_agreement_pct"),
                                          nmse=sum(row["hidden_state_nmse"] for row in layers)/len(layers))
                item["layerNmse"] = [row["hidden_state_nmse"] for row in layers]
        yield item


def monitor():
    from .quant_resume import pending
    with (ROOT / "config.layerwise.toml").open("rb") as config:
        settings = tomllib.load(config)
    limits = display_cache_policy(settings["layer_weight_cache"], MODEL)
    hardware = Hardware()
    previous = None
    formats = [dict(profile=name, sub=folder, bpw=TARGETS.get(name), rco=name in RCO,
                    bpwRange=MANUAL_LIMITS.get(name), gibPerBpw=MODELSIZE / 8 / 2**30)
               for name, folder in PROFILES.items()]
    once = "--once" in sys.argv
    next_catalog = 0.0
    next_sample = time.monotonic()
    try:
        while True:
            time.sleep(max(0, next_sample - time.monotonic()))
            now = time.monotonic()
            next_sample = now + 0.25
            hardware.sample()
            sample = dict(gpu=hardware.gpu, vram=hardware.vram, ram=hardware.ram,
                          cpu=hardware.cpu, **hardware.sensors)
            if now < next_catalog:
                print(json.dumps({"telemetry": sample}, allow_nan=False), flush=True)
                continue
            # Keep filesystem scans and journal reads off the fast sampling path.
            next_catalog = now + 1
            missing = missing_model_file(MODEL)
            event = dict(
                project=PROJECT_ID, formats=formats, quantResume=pending(), missingModel=missing,
                sources=[s for s in _sources() if not missing or s["folder"] != "models"],
                ggufs=list(_catalog()), originalModel=original_model(),
                **sample, busy=in_use(),
                model=str(MODEL), modelLabel=model_label(MODEL), journal=str(STAGED), fresh=str(STAGED),
                legacy=False, total=settings["n_trials"],
                limits=[limits["vram_target_percent"], limits["ram_target_percent"]],
            )
            try:
                path = active_journal()
                event.update(journal=str(path.parent), legacy=path.parent != STAGED)
                stat = path.stat() if path.is_file() else None
                refs = path.parent / "references"
                stamps = tuple(sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size)
                                      for p in refs.glob("Trial-*.json"))) if refs.resolve() == refs else ()
                stamp = (str(path), stat.st_mtime_ns, stat.st_size, stamps) if stat else ()
                if stamp != previous:
                    snap = Snapshot.read(path) if stat else Snapshot()
                    event["study"] = asdict(snap)
                    if stat:
                        event["study"]["created"] = stat.st_ctime
                        event["study"]["references"] = _history_references(path, snap)
                    previous = stamp
            except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
                event["problem"] = f"체크포인트 확인 중  {exc}"
            print(json.dumps(event, allow_nan=False), flush=True)
            if once:
                return
    except (BrokenPipeError, KeyboardInterrupt):
        return
    finally:
        hardware.close()


if __name__ == "__main__":
    monitor()
