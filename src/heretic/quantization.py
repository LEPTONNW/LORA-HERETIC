# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local quantization jobs and the GGUF catalog."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import sys
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .project_paths import MODEL, OUTPUT, QUANTIZATION, QUANT_TOOLS, ROOT
from .quant_budget import (IQ2_TARGET, IQ2_M_TARGET, MATRIXSIZE, MODELSIZE, OLD_IQ2_M,
                           UNIFIED, canonical, legacy_m, parse_bpw)
from .quant_refine_mix import MODES as REFINE_MODES
from . import nvfp4_modes

TOOLS = QUANT_TOOLS / "gsq31"
CACHE = ROOT / "cache" / "gsq31"
# Repeated repairs double the sampled rows. The XS worker accepts this full request.
MAX_REPAIR_ROWS = 1536
PROFILES = {
    "IQ2_XS": "IQ2_XS", "IQ2_S": "IQ2_S", "IQ2_M": "IQ2_M",
    "IQ3_XS": "IQ3_XS", "IQ3_S": "IQ3_S",
    "Q4_K_M": "Q4", "Q5_K_M": "Q5", "Q6_K": "Q6", "Q8_0": "Q8", "NVFP4": "NVFP4",
}
TARGETS = {"IQ2_XS": 2.50, "IQ2_S": IQ2_TARGET, "IQ2_M": IQ2_M_TARGET,
           "IQ3_XS": 3.30, "IQ3_S": 3.50,
           "Q4_K_M": 4.85, "NVFP4": 4.50, "Q6_K": 6.5625, "Q8_0": 8.50}
RCO = ("IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XS", "IQ3_S", "Q4_K_M")
CALIBRATED = RCO
QUALITY_SUFFIX = {"fast": "Fast", "balanced": "Balance", "high": "HQ", "high_plus": "Ultra",
                  **{mode: mode.capitalize() for mode in REFINE_MODES}}
_QUALITY_END = re.compile(r"(?:-(?:Fast|Balance|HQ|Ultra|Refine(?:16|24|32)?))+\Z", re.ASCII | re.IGNORECASE)
TOKEN_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json",
               "chat_template.jinja", "generation_config.json")


def plain(path):
    return not path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT


def sources():
    candidates = [OUTPUT]
    if OUTPUT.is_dir() and plain(OUTPUT):
        candidates.extend(sorted(p for p in OUTPUT.iterdir()
                                 if not (p.name.startswith(".trial-") and p.name.endswith(".partial"))))
    candidates.append(MODEL)
    result = []
    for folder in candidates:
        if not folder.is_dir() or not plain(folder) or folder.resolve() != folder:
            continue
        if not (folder / "config.json").is_file():
            continue
        if not any((folder / f).is_file() for f in ("model.safetensors", "model.safetensors.index.json")):
            continue
        try:
            cfg = json.loads((folder / "config.json").read_bytes())
        except (OSError, ValueError):
            continue
        if not isinstance(cfg, dict):
            continue
        text = cfg.get("text_config") or cfg
        if not isinstance(text, dict) or cfg.get("quantization_config") or text.get("quantization_config"):
            continue
        from .qwen4_nvfp4 import supported
        from .tui_status import model_label
        qwen = supported(cfg)
        qwen = qwen and (folder/"tiktoken.model").is_file()
        gemma = (cfg.get("model_type") == "gemma4" and text.get("num_hidden_layers")==60
                 and not text.get("enable_moe_block") and text.get("hidden_size")==5376)
        name = "Gemma-4-31B-it" if gemma else re.sub(r"[^\w.-]+", "-", model_label(folder)).strip("-.")
        name = name or str((cfg.get("architectures") or ["Model"])[0])
        if folder != MODEL:
            name += "-Heretic"
            log = folder / "layerwise-ara.json"
            if log.is_file():
                try:
                    meta = json.loads(log.read_bytes())
                    name += f"-Trial-{int(meta['trial']):03d}"
                except (KeyError, ValueError, TypeError):
                    pass
        item = dict(folder=folder.relative_to(ROOT).as_posix(), name=name[:104],
                    layers=text.get("num_hidden_layers", text.get("n_layer")),
                    architecture=cfg.get("model_type"), portable=not gemma)
        if qwen:
            item["qwenNvfp4"] = True
        result.append(item)
    return result


def _validate_name(name):
    if (not name or len(name) > 128 or name != name.strip() or name.endswith(".")
            or not re.fullmatch(r"[\w .()+-]+", name) or Path(name).is_reserved()
            or name.lower().endswith(".gguf")):
        raise ValueError("파일 이름만 입력하세요. 확장자와 경로는 자동으로 붙습니다.")


def base_name(name):
    """Remove only trailing quality tags, leaving model names and BPW intact."""
    return _QUALITY_END.sub("", name)


def output_name(name, quality_mode, *, repair_stem=None):
    """Name new exports consistently with Ink and leave old checkpoint paths intact."""
    from .quant_resume import active

    saved = active.state.get("identity") if active else None
    if saved and (name == saved["name"] or (not name and repair_stem is not None)):
        return saved["name"]
    if not name and repair_stem is not None:
        name = base_name(repair_stem)[:110] + "-R" + uuid4().hex[:8]
    _validate_name(name)
    suffix = "-" + QUALITY_SUFFIX[quality_mode]
    stem = base_name(name)[:128-len(suffix)]
    return base_name(stem) + suffix


def destination(name, profile, *, local=False):
    from .quant_resume import active
    _validate_name(name)
    if not local and active and active.state.get("output_dir"):
        from .quant_locations import validate_folder
        return validate_folder(Path(active.state["output_dir"])) / (name + ".gguf")
    folder = QUANTIZATION / (OLD_IQ2_M if profile == OLD_IQ2_M else PROFILES[profile])
    for path in (QUANTIZATION, folder):
        if path.resolve() != path or (path.exists() and (not plain(path) or not path.is_dir())):
            raise ValueError(f"일반 폴더가 필요합니다. {path}")
    return folder / (name + ".gguf")


def refine_target(name, profile):
    """Never reuse an existing model name, even if only its manifest remains."""
    target = destination(name, profile)
    stem = base_name(name)
    suffix = name[len(stem):]
    number = 1
    while (os.path.lexists(target) or os.path.lexists(target.with_suffix(".gguf.json"))
           or profile == "NVFP4" and (os.path.lexists(target.with_suffix(""))
                                      or os.path.lexists(target.with_name("mmproj-"+target.name)))):
        number += 1
        ending = f"-{number}" + suffix
        target = destination(stem[:128-len(ending)] + ending, profile)
    return target


def file_key(path, *, info=None):
    # Staged exports are renamed without changing their size or timestamp.
    if info is None:
        info = path.stat()
    location = (path.relative_to(QUANTIZATION).as_posix() if path.is_relative_to(QUANTIZATION)
                else path.as_posix().casefold())
    identity = f"{location}|{info.st_size}|{info.st_mtime_ns}"
    return hashlib.sha256(identity.encode()).hexdigest()[:32]


def _loop_file(key):
    if not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("Invalid GGUF id")
    path = CACHE / "loops" / (key + ".log")
    if path.resolve() != path or (path.exists() and (not plain(path) or path.stat().st_nlink != 1)):
        raise ValueError("Invalid loop counter")
    return path


def loop_count(key):
    try:
        return _loop_file(key).stat().st_size
    except (OSError, ValueError):
        return 0


def record_loop(key, activation):
    # One byte per affected request, no prompts, generated tokens or chat text.
    path = _loop_file(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as out:
        out.write({"fp4": b"4", "bf16": b"B"}.get(activation, b"8"))
    return loop_count(key)


def display_path(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(QUANTIZATION) else str(path)


def _model_paths():
    from .quant_locations import entries

    if not QUANTIZATION.is_dir() or not plain(QUANTIZATION):
        return
    for profile, sub in (*PROFILES.items(), ("IQ2_M", OLD_IQ2_M)):
        directory = QUANTIZATION / sub
        if not directory.is_dir() or not plain(directory):
            continue
        for path in sorted(directory.glob("*.gguf")):
            yield profile, path
    yield from entries()


def models():
    """Only offer finalized files emitted by this project. Do not accept paths over HTTP."""
    from . import qwen4_nvfp4
    for profile, path in _model_paths():
        sidecar = path.with_suffix(".gguf.json")
        try:
            if not path.is_file() or not plain(path) or not sidecar.is_file() or not plain(sidecar):
                continue
            if sidecar.stat().st_size > 64*1024**2:
                continue
            raw = sidecar.read_bytes()
            meta = json.loads(raw)
            meta["profile"] = canonical(meta["profile"])
            dual = qwen4_nvfp4.is_recipe(meta.get("recipe"))
            if dual:
                meta = qwen4_nvfp4.catalog_record(path, meta)
            mode = nvfp4_modes.validate(profile, meta.get("nvfp4_mode"))
            if (meta["profile"] != profile or meta["size"] != path.stat().st_size
                    or meta["id"] != file_key(path) or (meta["model"] != "gemma4-31b"
                    and meta.get("pipeline") != "portable-gsq-v1")):
                continue
            yield dict(id=meta["id"], name=path.stem, profile=profile, size=meta["size"],
                       bpw=meta.get("actual_bpw"), source=meta.get("source"),
                       portable=meta.get("pipeline") == "portable-gsq-v1",
                       servingOnly=dual,
                       nvfp4Refinable=dual and mode == "W4A16" and meta.get("refine_output", "both") == "both" and
                           (path.with_suffix("") / "model.safetensors.index.json").is_file(),
                       nvfp4_mode=mode,
                       hereticArchive=meta.get("container") == "heretic",
                       quality_mode=meta.get("quality_mode") or "legacy",
                       loops=loop_count(meta["id"]), receipt=hashlib.sha256(raw).hexdigest(),
                       folder=display_path(path)), path, meta
        except (OSError, ValueError, TypeError, KeyError):
            continue


def resolve_model(key):
    for item, path, meta in models():
        if key == item["id"]:
            return path, meta
    raise ValueError("GGUF 파일 또는 저장 정보가 변경되었습니다. 목록을 새로 고쳐 주세요.")


def guard_model(key, path):
    with lease():
        if resolve_model(key)[0] != path:
            raise ValueError("GGUF 파일이 변경되었습니다.")
        return path.open("rb")


def tokenizer_hash(folder):
    digest = hashlib.sha256()
    for name in TOKEN_FILES:
        path = folder / name
        if path.is_file():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def tokenizer_folder(key):
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("Invalid tokenizer fingerprint.")
    folder = QUANTIZATION / ".tokenizers" / key
    if folder.resolve() != folder:
        raise ValueError("Invalid tokenizer directory.")
    return folder


def retain_tokenizer(source):
    # One copy per distinct template/tokenizer. Never copy any model shards.
    key = tokenizer_hash(source)
    folder = tokenizer_folder(key)
    if not folder.exists():
        tmp = folder.with_name(key + "." + uuid4().hex + ".partial")
        tmp.mkdir(parents=True)
        for name in TOKEN_FILES:
            src = source / name
            if src.is_file():
                shutil.copyfile(src, tmp / name)
        if tokenizer_hash(tmp) != key:
            raise ValueError("토크나이저 복사 중 입력이 변경되었습니다.")
        tmp.rename(folder)
    elif tokenizer_hash(folder) != key:
        raise ValueError("저장된 토크나이저 정보가 원본과 다릅니다.")
    return key


def _base_work(signature):
    h = hashlib.sha256(signature.encode())
    from .quant_policy import FAST_VERSION
    h.update(("gsq31/public-1024/" + FAST_VERSION).encode())
    for path in sorted(TOOLS.iterdir()):
        # Allocation and serialization do not change GSQ measurements.
        if path.name not in {"allocate31.py", "export31.py"} and path.suffix in {".py", ".cu", ".jsonl", ".txt"}:
            h.update(path.name.encode())
            h.update(path.read_bytes())
    key = h.hexdigest()
    # An optional index can point to a verified pre-split cache without moving it.
    index = CACHE / (key + ".source")
    if index.is_file() and index.resolve() == index and plain(index):
        previous = index.read_text(encoding="ascii").strip()
        if re.fullmatch("[0-9a-f]{64}", previous):
            folder = CACHE / previous
            capture = folder / "capture.json"
            if capture.is_file() and capture.resolve() == capture and plain(capture):
                info = json.loads(capture.read_bytes())
                if (info.get("signature") == signature and info.get("sampled_train") == 4096
                        and info.get("train_tokens") == 1048576 and "esc_can" not in info
                        and info.get("fast_version") == FAST_VERSION):
                    return folder
    return CACHE / key


def _large_work(base):
    return CACHE / hashlib.sha256(("sensitivity-4000-v1/" + base.name).encode()).hexdigest()


def work_dir(signature):
    base = _base_work(signature)
    large = _large_work(base)
    # Keep the last completed measurement usable after an interrupted new scan.
    if (large/"sensitivity.json").is_file() or not (base/"sensitivity.json").is_file():
        return large
    return base


def _capture_work(signature, job, *, fresh=False):
    """Keep existing 64/65/1024-window jobs on the recipe and cache they started with."""
    from .quant_policy import FAST_VERSION, FIRST_ADAPTIVE
    current = _base_work(signature)
    large = _large_work(current)
    state = job.state if job else {}
    saved = state.get("identity")
    if not saved:
        chosen = large if fresh else work_dir(signature)
        if job:
            state["capture_windows"] = 4000 if chosen == large else 1024
            state["fast_version"] = FAST_VERSION
        return chosen, False
    if state.get("capture_windows") == 4000:
        if (saved.get("work") != large.name or saved.get("signature") != signature
                or state.get("fast_version") != FAST_VERSION):
            raise ValueError("Unknown 4,096,000-token sensitivity checkpoint")
        return large, False
    if "fast_version" in state:
        if state["fast_version"] not in (FIRST_ADAPTIVE, FAST_VERSION) or state.get("capture_windows") != 1024:
            raise ValueError("Unknown Fast checkpoint recipe.")
        if state["fast_version"] == FAST_VERSION:
            return current, False
    count = state.get("capture_windows",65)
    key = saved["work"]
    if (saved.get("signature") != signature or not re.fullmatch("[0-9a-f]{64}", key)
            or key == current.name or count not in (64,65,1024)):
        raise ValueError("Invalid legacy sensitivity checkpoint.")
    prior = CACHE / key
    manifest = prior / "capture.json"
    if prior.resolve() != prior or not prior.is_dir() or not plain(prior):
        raise ValueError("Missing legacy sensitivity directory.")
    if os.path.lexists(manifest):
        if manifest.resolve() != manifest or not manifest.is_file() or not plain(manifest):
            raise ValueError("Invalid legacy capture path.")
        info = json.loads(manifest.read_bytes())
        if (info.get("signature") != signature or info.get("train_tokens") != count*1024
                or info.get("sampled_train") != (4096 if count == 1024 else count*64)
                or info.get("fast_version") != state.get("fast_version")
                or bool(info.get("esc_can")) != (count==65)):
            raise ValueError("Legacy sensitivity data differs from the checkpoint.")
    elif state.get("stage") != "setup":
        raise ValueError("Missing legacy sensitivity manifest.")
    state["capture_windows"] = count
    return prior, count == 65


def allocator_signature():
    digest = hashlib.sha256((TOOLS / "allocate31.py").read_bytes())
    digest.update(Path(__file__).with_name("quant_budget.py").read_bytes())
    digest.update(Path(__file__).with_name("quant_rco.py").read_bytes())
    digest.update(Path(__file__).with_name("quant_gemma.py").read_bytes())
    return digest.hexdigest()


# The grouped revision only adds an opt-in High Quality branch to allocate31.
# These two exact code revisions share their cached single-budget plans.
_OLD_SINGLE = "3418e4fc27bac46ddb4a3c9bdc65d920e88c4a4d4ee0be585fd2c9540d1ebae1"
_FIRST_GROUPED = "d79a9684c0b039ab77b2501d48eb474263eeabb45e117a0324023b9475b35832"
_GUARDED = "14460b343b4e024a0982eb550fee650877f95c7dbf349f587ef816a1f04c4080"
_WIDE = "d3649bf57b8a80a5cf9b69480bcb13a397988c81b8d9ede47f680f1bf170a878"
_PREVIOUS_TIED = "3c9f4a867eceda28cab14e366a8fb2df5344c511deaccaa1953728f5f41a0d6b"
_ALIGNED_TIED = "52457f8e6e2cca1f807d2203aa6de8cf9c5a641992c5191a86e4ec9d4e33026d"
_FAST_TIED = "638d75ccceb76f5fb1224d8eb33cac19b60e9d46c0d3ace809a435c57412098e"
_BASE_TIED = "79e79d743cb9fe35c5d1d3bc0db8063b0321366c98c029c522df7a344e3c748c"
_IQ2_TIED = "2d98d00619062578c2e6777ad6dfcaf72fbae5cad3371236e717e211d16e565b"
_TIED = "409e69c28cfdb93a15be9c7e1c3b24e16fa30d3c6b5556cccea2840f406d0f8b"


def _legacy_allocator(saved, current):
    return saved == _OLD_SINGLE and current in (_FIRST_GROUPED, _GUARDED, _WIDE, _TIED)


def _compatible_allocator(saved, current):
    # Old jobs keep their original capture directory and format grid.
    return (saved == current or _legacy_allocator(saved, current)
            or (saved == _FIRST_GROUPED and current in (_GUARDED, _WIDE, _TIED))
            or (saved == _GUARDED and current in (_WIDE, _TIED))
            or (saved in (_WIDE, _PREVIOUS_TIED, _ALIGNED_TIED, _FAST_TIED, _BASE_TIED, _IQ2_TIED)
                and current == _TIED))


def current_plan(path, profile, *, target_bpw=None):
    if not path.is_file():
        return False
    try:
        from .quant_budget import WIDE_ORDER, WIDE_PROFILES, check_iq2_plan, check_wide_plan
        from . import quant_gemma as gemma

        expected = TARGETS[profile] if target_bpw is None else target_bpw
        plan = json.loads(path.read_bytes())
        previous, current = plan.get("allocator_signature"), allocator_signature()
        if not _compatible_allocator(previous, current):
            return False
        layouts = (plan, plan["alternative"]) if "alternative" in plan else (plan,)
        wide = "iq_formats" in plan
        if os.environ.get("HERETIC_GSQ_WIDE") == "1" and profile in WIDE_PROFILES and not wide:
            return False
        dual = wide and gemma.enabled(profile, expected)
        if dual:
            if tuple(x["embedding_type"] for x in layouts) != gemma.HEADS:
                return False
            a, b = layouts
            if a["bytes"] != b["bytes"] or a["projection_floors"] != b["projection_floors"]:
                return False
        for layout in layouts:
            if layout["profile"] != profile or layout["target"] != expected:
                return False
            if len(layout["plan"]) != 411 or not 0 <= expected - layout["payload_bpw"] < .001:
                return False
            if dual:
                if (layout.get("embedding_policy") != gemma.policy()
                        or layout["iq_formats"] != list(gemma.grid(profile))
                        or layout["matrix_bytes"].keys() != layout["plan"].keys()
                        or sum(layout["matrix_bytes"].values())+layout["fixed_f32_bytes"] != layout["bytes"]):
                    return False
                gemma.validate(profile, layout["plan"], head=layout["embedding_type"],
                               floors=layout["projection_floors"])
            elif "embedding_policy" in layout:
                return False
            elif wide:
                if profile not in WIDE_PROFILES or layout["iq_formats"] != list(WIDE_ORDER):
                    return False
                check_wide_plan(layout["plan"])
                for key, floor in layout["projection_floors"].items():
                    if WIDE_ORDER.index(layout["plan"][key]) < WIDE_ORDER.index(floor):
                        return False
            if legacy_m(profile):
                check_iq2_plan(layout["plan"], wide=wide)
        return True
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


@contextmanager
def lease():
    import msvcrt
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "job.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("이미 다른 창에서 양자화 작업을 실행 중입니다.") from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def calibrate(work, *, fresh=False, scan_only=False, profile=None, target_bpw=None):
    import torch
    from .quant_cache import delete_measurements, ensure_capture
    from .quant_resume import active as job

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GSQ에는 선택된 RTX GPU 한 대가 필요합니다.")

    def capture():
        print("GSQ · calibration 0/61", flush=True)
        if expanded:
            from .quant_capture import capture_large
            return capture_large(job)
        import capture_dense31
        capture_dense31.main()

    signature = os.environ["HERETIC_GSQ_SIGNATURE"]
    expanded = job.state.get("capture_windows") == 4000 if job else work == _large_work(_base_work(signature))
    if expanded:
        print("GSQ · 4,096,000 tokens · 4,000 × 1,024 · FineWeb-Edu / FineWeb2 / Stack-Edu", flush=True)
    ensure_capture(work, signature, capture)
    if expanded:
        from .quant_capture import check_capture
        check_capture(work, job)
    import iq31

    # The high-quality checkpoint retains the original arguments on resume.
    # Consume the reset before the first layer so a retry continues its scan.
    if fresh and not (job and job.state.get("measurements_reset")):
        count = delete_measurements(work, signature, RCO)
        if job:
            job.save(measurements_reset=True)
        action = f"민감도 기록 및 기본 배정표 {count}개 영구 삭제" if count else "이전 기록 없음"
        print(f"GSQ · 새로 하기 · {action} · {work.name[:12]}", flush=True)
    if not (work / "sensitivity.json").is_file():
        torch.manual_seed(314159)
        print("GSQ · sensitivity 0/411")
        iq31.scan()
    else:
        print("GSQ · sensitivity cache 411/411")
    if scan_only:
        return
    import allocate31
    plan_dir = work
    if target_bpw is not None:
        plan_dir = work / "manual" / f"{profile}-{target_bpw:.4f}"
        if plan_dir.resolve() != plan_dir:
            raise ValueError("Invalid manual BPW cache directory.")
        plan_dir.mkdir(parents=True, exist_ok=True)
    from .quant_resume import progress
    formats = (profile,) if profile in RCO else RCO
    progress(phase="Alloc", done=0, total=len(formats))
    for i, tag in enumerate(formats, 1):
        target = TARGETS[tag] if target_bpw is None else target_bpw
        plan = plan_dir / f"plan-{tag}.json"
        # Manual budgets live outside the shared plan set. A rescan invalidates them too.
        if (not current_plan(plan, tag, target_bpw=target)
                or plan.stat().st_mtime_ns < (work / "sensitivity.json").stat().st_mtime_ns):
            print(f"RCO · {tag} · {target:g} bpw")
            allocate31.solve(tag, target, plan_dir=plan_dir)
        progress(phase="Alloc", done=i, total=len(formats))
    print(f"GSQ · RCO OK · {plan_dir}")
    return plan_dir


def run(source, profile, name, *, fresh=False, prior=None, target_bpw=None, save_mode=None,
        quality_mode="fast", gsq_percent=None, protect_ara=False, nvfp4_mode=None,
        refine_output=None):
    from time import monotonic
    from .quant_resume import active as job
    if prior and profile == "NVFP4":
        if nvfp4_mode is not None and nvfp4_mode != prior.get("nvfp4_mode"):
            raise ValueError("NVFP4 재양자화는 기존 연산 입력 설정을 유지합니다.")
        nvfp4_mode = prior.get("nvfp4_mode")
    nvfp4_modes.validate(profile, nvfp4_mode)
    if nvfp4_mode:
        print(f"NVFP4 · {nvfp4_mode} · GPU input {nvfp4_modes.ACTIVATIONS[nvfp4_mode].upper()}", flush=True)
    started = monotonic()
    if quality_mode == "high_plus":
        from .quant_plus import parse_percent
        gsq_percent = parse_percent(gsq_percent)
        quality_mode = "high"
    elif gsq_percent is not None:
        raise ValueError("--gsq-percent requires --quality high_plus")
    refining = quality_mode in REFINE_MODES
    if refine_output is not None and (not refining or profile != "NVFP4"
                                     or refine_output not in nvfp4_modes.REFINE_OUTPUTS):
        raise ValueError("--refine-output requires Qwen4 W4A16 refinement")
    if protect_ara and not refining:
        raise ValueError("--protect-ara requires a refinement preset")
    if refining and profile == "NVFP4":
        if (nvfp4_mode != "W4A16" or not prior or save_mode != "separate"
                or fresh or target_bpw is not None or gsq_percent is not None):
            raise ValueError("Qwen4 W4A16 반복 품질개선은 기존 이중 저장본에서 별도 이름으로 진행합니다.")
        from .qwen4_refine import refine
        if refine_output is not None:
            return refine(source, prior, name, quality_mode, output=refine_output)
        return refine(source, prior, name, quality_mode)
    if quality_mode not in ("fast", "balanced", "high", *REFINE_MODES) or (quality_mode != "fast" and profile not in (*RCO,"GSQ")):
        raise ValueError("Choose Fast for fixed formats.")
    if fresh and not prior and profile != "GSQ":
        raise ValueError("새로 하기는 민감도 측정 또는 재측정에서만 선택할 수 있습니다.")
    selected = next((s for s in sources() if s["folder"] == source), None)
    if selected and selected.get("qwenNvfp4") and profile == "NVFP4":
        if (quality_mode != "fast" or prior is not None or save_mode is not None
                or target_bpw is not None or fresh or protect_ara or gsq_percent is not None):
            raise ValueError("NVFP4 이중 저장 옵션을 확인하세요.")
        from .tui_status import in_use
        if in_use():
            raise RuntimeError("진행 중인 Trial 작업을 먼저 마쳐 주세요.")
        _validate_name(name)
        from .qwen4_nvfp4 import export
        if nvfp4_mode is not None:
            return export(source, name, nvfp4_mode=nvfp4_mode)
        return export(source, name)
    if profile == "NVFP4":
        nvfp4_modes.bind_mode(job, nvfp4_mode)
    if selected and selected.get("portable"):
        from .tui_status import in_use
        if in_use():
            raise RuntimeError("진행 중인 Trial 작업을 먼저 마쳐 주세요.")
        if profile not in PROFILES and profile != "GSQ":
            raise ValueError(profile)
        if target_bpw is not None:
            target_bpw = parse_bpw(profile, target_bpw)
        from .qwen4_runtime import activate
        activate(ROOT/source)
        from .quant_portable import run as portable_run
        return portable_run(source, profile, name, fresh=fresh, prior=prior, save_mode=save_mode,
                            mode="high_plus" if gsq_percent else quality_mode, percent=gsq_percent,
                            target_bpw=target_bpw, protect_ara=protect_ara)
    if profile == "GSQ":
        mode = "새로 하기" if fresh else "기존 기록 그대로 쓰기"
        print(f"GSQ · 민감도 측정 · {mode}", flush=True)
    else:
        label = quality_mode if gsq_percent is None else f"high_plus · {gsq_percent}%"
        print(f"GGUF · quality mode {label}", flush=True)
    from .tui_status import in_use
    if (prior is None and save_mode is not None) or (prior is not None and save_mode not in ("replace", "separate")):
        raise ValueError("재양자화 저장 방식을 확인하세요.")
    if target_bpw is not None:
        target_bpw = parse_bpw(profile, target_bpw)
        print(f"RCO · {profile} · 수동 목표 {target_bpw:g} bpw · "
              f"텐서 약 {MODELSIZE * target_bpw / 8 / 2**30:.2f} GiB", flush=True)
    if in_use():
        raise RuntimeError("진행 중인 Trial 작업을 먼저 마쳐 주세요.")
    if not selected:
        raise ValueError("선택한 입력 모델을 찾을 수 없습니다.")
    folder = ROOT / source
    target = None
    recover = bool(job and job.state.get("publication"))
    if profile != "GSQ":
        name = output_name(name, "high_plus" if gsq_percent is not None else quality_mode)
        if refining and job and "identity" in job.state:
            # The initial name may have been numbered after the command was recorded.
            name = job.state["identity"]["name"]
        elif refining:
            name = refine_target(name, profile).stem
        target = destination(name, profile)
        if not refining and not recover and (os.path.lexists(target) or os.path.lexists(target.with_suffix(".gguf.json"))):
            raise FileExistsError(f"같은 이름의 결과물이 있습니다. 다른 이름을 입력하세요. {target}")
        if refining and os.environ.get("HERETIC_INK_SAVE") == "1":
            print(f"HERETIC-REFINE-OUTPUT {name}", flush=True)
        print(f"GGUF · {target.name}", flush=True)
    if refining and (not prior or save_mode != "separate" or fresh or target_bpw is not None
                     or profile not in RCO or source == "models"):
        raise ValueError("반복 품질개선에는 ARA 병합 BF16과 이에 대응하는 기존 GGUF가 필요합니다.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HERETIC_CHAT_SOURCE"] = str(QUANT_TOOLS / "llama.cpp-b12977")
    if prior or profile in CALIBRATED or profile == "GSQ":
        from .trial_runtime import ensure_torch
        ensure_torch()
    from .layer_stream import Checkpoint
    store = Checkpoint(folder)
    if prior and (prior["signature"] != store.signature or prior["source"] != source or
                  prior["profile"] != profile or prior["tokenizer"] != tokenizer_hash(folder)):
        raise ValueError("GGUF에 기록된 원본 safetensors 또는 토크나이저와 현재 입력이 다릅니다.")
    text = [e for k, e in store.entries.items() if k.startswith("model.language_model.")]
    cfg = json.loads((folder / "config.json").read_bytes())
    if (len(text) != 832 or any(e.dtype != "BF16" for e in text)
            or cfg.get("model_type") != "gemma4" or cfg["text_config"]["num_hidden_layers"] != 60):
        raise ValueError("Gemma 4 31B Dense의 병합된 BF16 safetensors가 필요합니다.")
    if job and target and not recover and (refining or (profile not in RCO and not prior)):
        from .quant_storage import reserve
        # Fixed exports write a single GGUF. Refine also keeps two working copies.
        estimate = (3 * prior["size"] + 4 * 2**30 if refining else
                    math.ceil(MODELSIZE * TARGETS.get(profile, 5.5) / 8))
        reserve(job, name, profile, estimate + 2 * 2**30 - job.free_slots())
        target = destination(name, profile)
    work, legacy_window = _capture_work(store.signature, job, fresh=fresh)
    if work.resolve() != work:
        raise ValueError("Invalid calibration cache directory")
    legacy = False
    from .quant_policy import VERSION as evaluation_version, FAST_VERSION
    if job:
        from .quant_calibration import enable_for_new_job
        if refining:
            from .quant_calibration import ALIGNED
            if not (folder / "layerwise-ara.json").is_file():
                raise ValueError("ARA 병합 기록이 없습니다.")
            from .quant_groups import bind_protection
            bind_protection(job, folder, store.entries, protect_ara)
            from .quant_refine_mix import RECIPE as refine_mix, RECIPES as refine_mixes
            if "identity" not in job.state:
                job.state.update(kl_recipe=refine_mix, refine_steps=REFINE_MODES[quality_mode])
            elif job.state.get("kl_recipe") in refine_mixes:
                if job.state.get("refine_steps") != REFINE_MODES[quality_mode]:
                    raise ValueError("Refinement step count changed on resume")
            elif quality_mode == "refine":
                job.state.setdefault("kl_recipe", ALIGNED)
            else:
                raise ValueError("Incompatible refinement checkpoint")
            job.state.setdefault("scale_kl_recipe", "ggml-scale-v1")
        elif profile != "GSQ":
            enable_for_new_job(job, quality_mode, gsq_percent)
        allocator = allocator_signature()
        previous = job.state.get("identity", {}).get("allocator")
        legacy = _legacy_allocator(previous, allocator)
        if previous is None:
            from .quant_guard import VERSION, ACCEPTANCE, OUTPUT_FIRST
            from .quant_sampling import VERSION as sampling_version
            if profile in RCO or prior:
                job.state["acceptance_policy"] = ACCEPTANCE if refining else OUTPUT_FIRST
            if quality_mode == "fast":
                job.state["fast_save"] = True
            else:
                job.state["rco_sampling"] = sampling_version
                job.state["quality_policy"] = VERSION
            job.state["evaluation_policy"] = evaluation_version
            job.state["iq_policy"] = UNIFIED
            if profile != "GSQ":
                from .quant_bench_data import VERSION as benchmark_version
                job.state["benchmark_recipe"] = benchmark_version
                from .quant_depth import recipe
                depth_recipe = recipe(profile, target_bpw or TARGETS.get(profile))
                if depth_recipe and not refining:
                    job.state["depth_recipe"] = depth_recipe
        job.bind(source, profile, name, store.signature, tokenizer_hash(folder), work,
                 previous if _compatible_allocator(previous, allocator) else allocator, prior["id"] if prior else None)
        if legacy:
            print("RCO · resume · previous single-budget search", flush=True)
        started = job.start
        if recover:
            result = job.state["publication"]
            staged = job.path("publish.part")
            src = staged if staged.exists() else target
            if src.resolve() != src or src.stat().st_nlink != 1:
                raise ValueError("Invalid publication path")
            with src.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != result["sha256"]:
                    raise ValueError("Interrupted publication checksum mismatch")
            if src == staged:
                staged.rename(target)
            return _publish_manifest(target, job.path("publish.partial.json"), result, recovering=True)
        if "benchmark_recipe" in job.state:
            from .quant_bench import bind as bind_benchmark
            bind_benchmark(job, folder)
    work.mkdir(parents=True, exist_ok=True)
    plus = None
    if gsq_percent is not None:
        if job and job.state.get("post_recipe") and job.state.get("joint_finished"):
            # No need to read the High+ corpus again for a Refine-only resume.
            from types import SimpleNamespace
            plus = SimpleNamespace(metadata=job.state["gsq_plus"])
        else:
            from .quant_plus import prepare
            plus = prepare(folder, ROOT/"cache"/"gsq-plus", tokenizer_hash(folder), gsq_percent, job)
    os.environ.update(HERETIC_GSQ_INPUT=str(folder), HERETIC_GSQ_WORK=str(work),
                      HERETIC_GSQ_WIDE="1" if not job or job.state["capture_windows"] in (1024,4000) else "0",
                      HERETIC_GSQ_ALIGNED="1" if not job or job.state.get("evaluation_policy") == evaluation_version else "0",
                      HERETIC_GSQ_ADAPTIVE="1" if not job or "fast_version" in job.state else "0",
                      HERETIC_GSQ_FAST_COMPARE="1" if not job or job.state.get("fast_version") == FAST_VERSION else "0",
                      HERETIC_GSQ_LEGACY_IQ="1" if job and previous and previous not in (allocator, _PREVIOUS_TIED, _ALIGNED_TIED, _FAST_TIED, _BASE_TIED, _IQ2_TIED) else "0",
                      HERETIC_GSQ_LEGACY_65="1" if legacy_window else "0",
                      HERETIC_GSQ_UNIFIED=job.state.get("iq_policy", "legacy") if job else UNIFIED,
                      HERETIC_GSQ_DEPTH_PAIR="", HERETIC_GSQ_SIGNATURE=store.signature)
    if job and job.state.get("depth_recipe") and target_bpw is not None and target_bpw != TARGETS[profile]:
        from .quant_depth import manual_pair
        from .trial_gguf import _tools
        os.environ["HERETIC_GSQ_DEPTH_PAIR"] = f"{profile}:{target_bpw:.4f}"
        if "depth_pair" not in job.state:
            job.save(depth_pair=manual_pair(profile, target_bpw, store.entries, _tools()[0]))
        if not job.state["depth_pair"]:
            os.environ["HERETIC_GSQ_DEPTH_PAIR"] = ""
            print(f"RCO · {profile} {target_bpw:g} bpw · 공유 임베딩 두 후보를 같은 용량으로 "
                  "배정할 수 없어 Q8_0 기본 배정을 사용합니다.", flush=True)
    sys.path.insert(0, str(TOOLS))
    if job and any(job.state.get(stage + "_recipe") and not job.state.get(stage + "_finished")
                   for stage in (("joint", "kl") if job.state.get("post_recipe") else ("joint", "kl", "scale_kl"))):
        from .quant_calibration import prepare as prepare_calibration
        prepare_calibration(job, folder, "high" if refining else quality_mode)
        if job.state.get("block_recipe") and not job.state.get("joint_finished"):
            from .quant_high import configure
            configure(job, folder, ROOT/"cache"/"gsq-plus", plus)
    print(f"{source} · {profile} · {store.signature[:12]}")
    pair_info = None
    if not refining and (profile == "GSQ" or profile in RCO) and (folder/"ara-weights.json").is_file():
        from .trial_pair import paired_source
        import dense31 as d
        from native31 import library

        if d.store.signature != store.signature:
            raise ValueError("GSQ source differs from the selected checkpoint")
        # dense31 owns its own Checkpoint in this worker. Keep an independent
        # BF16 reader for the quality report and unchanged cache signatures.
        shared, pair_info = paired_source(store, library)
        d.pair_info = pair_info
        d.reference_store = store
        d.store.entries.update(shared)
    repair = baseline = None
    reference = {} if quality_mode != "fast" else None
    plan_work = work
    if refining:
        if not job:
            raise RuntimeError("반복 품질개선은 체크포인트 세션이 필요합니다.")
    elif prior and job and "repair" in job.state:
        repair, baseline = job.state["repair"], job.state["baseline"]
        # A resumed pre-isolation repair may only be downgraded to keeping both.
        if save_mode == "separate":
            repair["save_mode"] = "separate"
        if not re.fullmatch("[0-9a-f]{32}", repair["cache_id"]):
            raise ValueError("Invalid repair checkpoint")
        plan_work = work/"repairs"/repair["cache_id"]
        if plan_work.resolve() != plan_work or not (plan_work/"sensitivity.json").is_file():
            raise ValueError("Missing repair data")
        calibrate(work, scan_only=True)
    elif prior:
        from .quant_repair import rescan
        from .quant_report import quality_report
        previous_path, previous = resolve_model(prior["id"])
        if previous != prior:
            raise ValueError("승인한 기존 GGUF 정보가 변경되었습니다.")
        print("GGUF · 기존 파일을 동일 평가 세트로 측정 중", flush=True)
        baseline = quality_report(previous_path,label="previous",reference=reference)
        reuse = not fresh and (work/"sensitivity.json").is_file()
        calibrate(work, scan_only=True, fresh=fresh)
        plan_work, repair = rescan(work, prior, reuse, baseline, fresh=fresh, target_bpw=target_bpw)
        repair.update(save_mode=save_mode, previous_bpw=prior.get("actual_bpw"))
        if job:
            job.save("repair", repair=repair, baseline=baseline)
    elif profile in CALIBRATED or profile == "GSQ":
        plan_work = calibrate(work, fresh=fresh, profile=profile, target_bpw=target_bpw)
    if not target:
        if quality_mode != "fast":
            from .quant_measure import second_pass
            second_pass(work, json.loads((work/"sensitivity.json").read_bytes()), quality_mode, job)
        return
    import export31
    if plan_work != work:
        # Only allocate/export use the job-specific plan. iq31 reads the source capture.
        export31.work = plan_work
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = job.path("publish.part") if job else target.with_suffix(f".{uuid4().hex}.partial")
    try:
        if refining:
            from .quant_refine import refine
            result = refine(job, prior, tmp)
            if result is None:
                return None
        elif profile in RCO or repair:
            if job:
                job.export_context = dict(model="gemma4-31b", profile=profile, source=source,
                    manual_bpw=target_bpw is not None, default_bpw=TARGETS.get(profile),
                    signature=store.signature, tokenizer=job.state["identity"]["tokenizer"],
                    quality_mode="high_plus" if plus is not None else quality_mode)
            from .quant_selection import choose
            result = choose(tmp,profile,name,plan_work,prior=prior,repair=repair,baseline=baseline,
                            group_source=(folder, pair_info) if quality_mode in ("balanced", "high") and not legacy else None,
                            quality_mode=quality_mode, started=started, reference=reference, plus=plus,
                            target_bpw=target_bpw)
            if job and job.state.get("output_dir"):
                target, tmp = destination(name, profile), job.path("publish.part")
            if result is None:
                return None
        else:
            from .quant_report import quality_report
            from .quant_resume import progress
            progress(phase="Encode", done=0, total=1)
            if job and "fixed_candidate" in job.state:
                result = dict(job.state["fixed_candidate"])
                with tmp.open("rb") as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != result["sha256"]:
                        raise ValueError("Fixed-format GGUF checkpoint checksum mismatch")
            else:
                with tmp.open("w+b" if job else "x+b") as file:
                    result = export31.write_candidate(file,profile,name)
                    if job:
                        result["sha256"] = job.seal(file)
                        job.save("GGUF · evaluation", fixed_candidate=dict(result))
            progress(phase="Verify", done=0, total=1)
            result["quality"] = quality_report(tmp)
            progress(phase="Save", done=0, total=1)
        if Checkpoint(folder).signature != store.signature:
            raise ValueError("저장 중 입력 파일이 변경되었습니다.")
        if pair_info:
            result["ara_input"] = dict(pair_info, reference="merged BF16",
                                       shared_weights="decoded from merged GGUF")
        if plus is not None:
            result["gsq_plus"] = plus.metadata
            quality_mode = "high_plus"
        if nvfp4_mode is not None:
            result["nvfp4_mode"] = nvfp4_mode
        result.update(quality_mode=quality_mode, elapsed_seconds=round(monotonic()-started,3),
                      model="gemma4-31b", profile=profile, source=source,
                      manual_bpw=prior.get("manual_bpw", False) if refining else target_bpw is not None,
                      default_bpw=TARGETS.get(profile),
                      signature=store.signature, tokenizer=retain_tokenizer(folder),
                      size=tmp.stat().st_size)
        # Publish the catalog record last so incomplete artifacts cannot be served.
        with tmp.open("r+b") as file:
            os.fsync(file.fileno())
        if job:
            from .quant_decision import final, needs_decision
            if refining or needs_decision(result):
                return final(job, result)
            job.save("manifest", publication=result)
        tmp.rename(target)
        manifest = job.path("publish.partial.json") if job else tmp.with_suffix(".partial.json")
        return _publish_manifest(target, manifest, result)
    finally:
        if tmp.exists():
            print(f"저장 중단 · 미완성 파일은 서빙 목록에 표시되지 않습니다. {tmp}")


def _publish_manifest(target, manifest, result, *, recovering=False):
    if not target.is_relative_to(QUANTIZATION):
        from .quant_locations import register
        register(target, result["profile"])
    result["id"] = file_key(target)
    side = target.with_suffix(".gguf.json")
    if recovering and side.is_file():
        if json.loads(side.read_bytes()) != result:
            raise ValueError("Published GGUF record differs from checkpoint")
    else:
        with manifest.open("w" if recovering else "x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        manifest.rename(side)
    quality = result.get("quality") or {}
    if quality.get("layers") and "kl_p95" in quality.get("metrics", {}):
        from .quant_report import report_line
        print(f"GGUF · saved · {quality['input_set']} · {report_line(quality)}", flush=True)
    status = "GGUF · 단계별 최고 후보 보존" if result.get("stage_archive") else "GGUF OK"
    print(f"{status} · {target} · {result['size']/2**30:.2f} GiB", flush=True)
    return result


def listen_for_cancel():
    """Do not hold the Windows CRT stdin lock during native DLL imports."""
    import _thread
    import ctypes as C
    import msvcrt
    import time
    from ctypes import wintypes as W

    if sys.stdin is None or sys.stdin.isatty():
        return
    fd = sys.stdin.fileno()
    handle = msvcrt.get_osfhandle(fd)
    peek = C.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
    peek.argtypes = [W.HANDLE, W.LPVOID, W.DWORD, W.LPVOID, C.POINTER(W.DWORD), W.LPVOID]
    peek.restype = W.BOOL
    available = W.DWORD()
    pending = b""
    while peek(handle, None, 0, None, C.byref(available), None):
        if not available.value:
            time.sleep(.1)
            continue
        data = os.read(fd, min(available.value, 64))
        if not data:
            return
        pending += data
        while b"\n" in pending:
            command, pending = pending.split(b"\n", 1)
            if command.startswith(b"save-answer "):
                from .quant_decision import receive
                receive(command.decode("ascii", errors="ignore"))
            elif command.startswith(b"checkpoint "):
                from .disk_guard import reply
                reply(json.loads(command[11:]))
            elif command.strip() == b"cancel":
                state = sys.modules.get("heretic.quant_plus_state")
                if not state or not state.defer_pause():
                    _thread.interrupt_main()
                # Only Ink may still need the pipe for an emergency save path.
                if os.environ.get("HERETIC_INK_DISK") != "1":
                    return
        if len(pending) > 65536:
            return


def main():
    from threading import Thread
    from .disk_guard import watch, reply

    def commands():
        try:
            listen_for_cancel()
        finally:
            if os.environ.get("HERETIC_INK_SAVE") == "1":
                from .quant_decision import disconnected
                disconnected()
            if os.environ.get("HERETIC_INK_DISK") == "1":
                reply(None)
    Thread(target=commands, daemon=True, name="quant-cancel").start()
    from .quant_resume import session
    def request(data):
        print("HERETIC-DISK-PATH", json.dumps(data), flush=True)
    picker = request if os.environ.get("HERETIC_INK_DISK") == "1" else None
    with lease(), watch(lambda drive: print("HERETIC-DISK-LOW", drive, flush=True), picker,
                        choosing_output="GSQ" not in sys.argv[1:]), session(sys.argv[1:]) as args:
        from .quant_resume import active
        if "GSQ" in args:
            from .disk_guard import check
            check(ROOT)
        if active and active.state.get("save_declined"):
            raise SystemExit(3)
        if active and active.state.get("save_offer"):
            from .quant_decision import resolve
            if resolve(active) is not None:
                return
        from .bf16_cache import cache_session
        with cache_session():
            _dispatch(args)


def _dispatch(args):
    quality_mode = "fast"
    if args[:1] == ["--measure-quality"]:
        if (len(args) not in (5,6) or args[1] not in ("balanced","high")
                or args[-2] != "GSQ" or (len(args)==6 and args[2] != "--fresh-measurements")):
            raise ValueError("Invalid measurement arguments")
        quality_mode, args = args[1], args[2:]
    if args[:1] == ["--quality"]:
        if len(args) < 2 or args[1] not in QUALITY_SUFFIX:
            raise ValueError("--quality " + " | ".join(QUALITY_SUFFIX))
        quality_mode, args = args[1], args[2:]
    if quality_mode in REFINE_MODES:
        from .quant_repair import _approved_pair, _idle
        options = {}
        if args[:1] == ["--protect-ara"]:
            options["protect_ara"] = True
            args = args[1:]
        if args[:1] == ["--refine-output"]:
            if len(args) != 5 or args[1] not in nvfp4_modes.REFINE_OUTPUTS:
                raise ValueError("Expected --refine-output both|safetensors|gguf")
            options["refine_output"], args = args[1], args[2:]
        if len(args) != 3:
            raise ValueError("Expected GGUF id, receipt and a separate output name")
        key, receipt, name = args
        _, _, prior = _approved_pair(key, receipt)
        _idle(key)
        if not run(prior["source"], prior["profile"], name, prior=prior,
                   save_mode="separate", quality_mode=quality_mode, **options):
            raise SystemExit(3)
        return
    options = {}
    if quality_mode == "high_plus":
        from .quant_plus import parse_percent
        if args[:1] != ["--gsq-percent"] or len(args) < 2:
            raise ValueError("High Quality+ requires --gsq-percent 1..100")
        options["gsq_percent"] = parse_percent(args[1])
        args = args[2:]
    elif args[:1] == ["--gsq-percent"]:
        raise ValueError("--gsq-percent requires --quality high_plus")
    fresh = args[:1] == ["--fresh-measurements"]
    if fresh:
        args = args[1:]
    target_bpw = None
    if args[:1] == ["--bpw"]:
        if len(args) < 5:
            raise ValueError("Missing manual bpw or quantization arguments.")
        target_bpw, args = args[1], args[2:]
    if args[:1] == ["--nvfp4-mode"]:
        if len(args) != 5 or args[3] != "NVFP4":
            raise ValueError("Expected --nvfp4-mode W4A4|W4A8|W4A16 SOURCE NVFP4 NAME")
        options["nvfp4_mode"] = nvfp4_modes.validate(args[3], args[1])
        args = args[2:]
    modes = {"--replace-approved": "replace", "--save-separate": "separate"}
    if args and args[0] in modes:
        from .quant_repair import rebuild
        if len(args) != 4:
            raise ValueError("재양자화에 필요한 파일 정보가 누락되었습니다.")
        if not rebuild(*args[1:], fresh=fresh, quality_mode=quality_mode, target_bpw=target_bpw, save_mode=modes[args[0]], **options):
            raise SystemExit(3)
        return
    if len(args) != 3:
        raise ValueError("양자화 입력, 형식 및 파일 이름을 확인하세요.")
    args = [args[0], canonical(args[1]), args[2]]
    print(f"{args[1]} · {args[0]} · 작업 환경 준비 중", flush=True)
    result = run(*args, fresh=fresh, quality_mode=quality_mode, target_bpw=target_bpw, **options)
    if args[1] != "GSQ" and result is None:
        raise SystemExit(3)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("양자화 작업을 중단했습니다.")
        raise SystemExit(130)
