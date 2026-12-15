# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only status stream for Ink. Never load the model or open the journal for writing."""

import json
import sys
import time
import tomllib
from dataclasses import asdict

from .project_paths import MODEL, ROOT, STAGED, PROJECT_ID, active_journal, missing_model_file
from .quantization import PROFILES, TARGETS, RCO, sources, models
from .quant_budget import MANUAL_LIMITS, MODELSIZE
from .tui_status import Hardware, Snapshot, in_use


def monitor():
    from .quant_resume import pending
    with (ROOT / "config.layerwise.toml").open("rb") as config:
        settings = tomllib.load(config)
    limits = settings["layer_weight_cache"]
    hardware = Hardware()
    previous = None
    formats = [dict(profile=name, sub=folder, bpw=TARGETS.get(name), rco=name in RCO,
                    bpwRange=MANUAL_LIMITS.get(name), gibPerBpw=MODELSIZE / 8 / 2**30)
               for name, folder in PROFILES.items()]
    try:
        while True:
            hardware.sample()
            missing = missing_model_file(MODEL)
            event = dict(
                project=PROJECT_ID, formats=formats, quantResume=pending(), missingModel=missing,
                sources=[s for s in sources() if not missing or s["folder"] != "models"],
                ggufs=[item for item, _, _ in models()],
                gpu=hardware.gpu, vram=hardware.vram, ram=hardware.ram, busy=in_use(),
                model=str(MODEL), journal=str(STAGED), fresh=str(STAGED),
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
            if "--once" in sys.argv:
                return
            time.sleep(1)
    except (BrokenPipeError, KeyboardInterrupt):
        return
    finally:
        hardware.close()


if __name__ == "__main__":
    monitor()
