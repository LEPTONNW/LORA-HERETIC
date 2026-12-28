# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only status stream for Ink. Never load the model or open the journal for writing."""

import json
import sys
import time
import tomllib
from dataclasses import asdict

from .project_paths import MODEL, ROOT, STAGED, PROJECT_ID, active_journal, missing_model_file
from .qwen4_runtime import display_cache_policy
from .quantization import PROFILES, TARGETS, RCO, sources, models
from .quant_budget import MANUAL_LIMITS, MODELSIZE
from .tui_status import Hardware, Snapshot, in_use, model_label


def _catalog():
    for item, _, meta in models():
        quality = meta.get("quality") or {}
        metrics = quality.get("metrics", {})
        if item["profile"] in RCO and str(item.get("source", "")).split("/")[0] == "output":
            layers = quality.get("layers", [])
            if (isinstance(layers, list) and len(layers) == 60
                    and all(isinstance(row, dict) and isinstance(row.get("hidden_state_nmse"), (float,int))
                            for row in layers)):
                item["lastScores"] = dict(kl=metrics.get("kl_divergence"), top1=metrics.get("top1_agreement_pct"),
                                          nmse=sum(row["hidden_state_nmse"] for row in layers)/60)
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
                sources=[s for s in sources() if not missing or s["folder"] != "models"],
                ggufs=list(_catalog()),
                **sample, busy=in_use(),
                model=str(MODEL), modelLabel=model_label(MODEL), journal=str(STAGED), fresh=str(STAGED),
                legacy=False, total=settings["n_trials"],
                limits=[limits["vram_target_percent"], limits["ram_target_percent"]],
            )
            try:
                path = active_journal()
                event.update(journal=str(path.parent), legacy=path.parent != STAGED)
                stat = path.stat() if path.is_file() else None
                stamp = (str(path), stat.st_mtime_ns, stat.st_size) if stat else ()
                if stamp != previous:
                    snap = Snapshot.read(path) if stat else Snapshot()
                    event["study"] = asdict(snap)
                    if stat:
                        event["study"]["created"] = stat.st_ctime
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
