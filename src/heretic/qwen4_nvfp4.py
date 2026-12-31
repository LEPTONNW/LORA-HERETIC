# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixed-format Qwen4 35B-A3B export for tab 5. Keep catalog imports lightweight."""
import hashlib
import json
import os
import re
import shutil
from collections import Counter

from .project_paths import MODEL, ROOT

COMPAT = ("tokenizer.json", "merges.txt", "vocab.json", "chat_template.jinja", "tokenizer_config.json")
ASSETS = ("tiktoken.model", "tokenizer_config.json", "tokenization_qwen4.py", "encoding_qwen4.py",
          "processing_qwen4.py", "qwen4_detector.py", "generation_config.json", "processor_config.json",
          "preprocessor_config.json", "video_preprocessor_config.json", "configuration.json",
          "chat_template.jinja", "LICENSE", "NOTICE", "layerwise-ara.json")
RECIPE = "qwen4-35b-a3b-w4a4-ple8-v1"


def supported(cfg):
    if not isinstance(cfg, dict):
        return False
    text = cfg.get("text_config") or {}
    return (cfg.get("model_type") == "qwen4_moe" and isinstance(text, dict)
            and not cfg.get("quantization_config") and not text.get("quantization_config")
            and all(text.get(k) == v for k, v in dict(
                num_hidden_layers=40, hidden_size=2048, moe_intermediate_size=512, num_experts=256,
                num_experts_per_tok=8, split_ngram_parts=128, ple_layer_ids=[2], hc_count=4).items()))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def copy_compat(folder, out):
    source = folder/"tokenizer-compat"
    if source.is_dir():
        target = out/"tokenizer-compat"
        target.mkdir(exist_ok=True)
        for name in COMPAT:
            if (source/name).is_file():
                shutil.copyfile(source/name, target/name)


def compat_root(folder):
    for candidate in (folder, MODEL):
        if not all((candidate/"tokenizer-compat"/k).is_file() for k in COMPAT):
            continue
        if candidate != folder:
            if not all((candidate/k).is_file() and digest(folder/k) == digest(candidate/k)
                       for k in ("tiktoken.model", "encoding_qwen4.py", "tokenization_qwen4.py")):
                continue
            print("Qwen4 · identical tokenizer verified · using models/tokenizer-compat", flush=True)
        return candidate
    raise FileNotFoundError("GGUF 변환에는 입력 토크나이저와 일치하는 tokenizer-compat 폴더가 필요합니다.")


def configs(cfg):
    from .qwen4_pack import BASE, PLE, experts

    text = cfg["text_config"]
    excluded = ["lm_head", BASE+".embed_tokens", BASE+".hyper_connection_mixer*", "model.visual*", "mtp*"]
    layers = {}
    for i in range(text["num_hidden_layers"]):
        layers[experts(i)] = {"quant_algo": "NVFP4", "group_size": 16}
        prefix = f"{BASE}.layers.{i}."
        names = ["attn_hyper_connection*", "mlp.gate", "mlp.shared_expert*", "mlp.shared_expert_gate",
                 "mlp_hyper_connection*", "linear_attn*" if text["layer_types"][i] == "linear_attention"
                 else "self_attn*"]
        if i == 1:
            names += ["ple.conv1d", "ple.key_proj", "ple.value_proj"]
        excluded.extend(prefix+k for k in names)
    fp4 = dict(dynamic=False, num_bits=4, type="float", group_size=16)
    fp8 = dict(dynamic=False, num_bits=8, type="float")
    groups = {"group_0": dict(input_activations=fp4, weights=fp4, targets=sorted(layers)),
              "group_1": dict(input_activations=fp8, weights=fp8, targets=[PLE])}
    layers[PLE] = {"quant_algo": "FP8"}
    # Reader compatibility. The actual implementation and calibration are recorded separately.
    producer = dict(name="modelopt", version="0.0.0")
    common = dict(quant_algo="MIXED_PRECISION", quantized_layers=layers)
    qc = dict(**common, config_groups=groups, ignore=sorted(excluded), quant_method="modelopt", producer=producer)
    hf = dict(producer=producer, quantization=dict(**common, kv_cache_quant_algo=None, exclude_modules=sorted(excluded)))
    return dict(cfg, quantization_config=qc), hf


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def catalog_record(path, record):
    """Recognize sealed dual exports, including those predating the serving index."""
    from .quantization import file_key

    files = record.get("files")
    entry = files.get(path.name) if isinstance(files, dict) else None
    if (record.get("recipe") != RECIPE or record.get("model") != "qwen4-35b-a3b"
            or record.get("profile") != "NVFP4" or record.get("exporter") != "LORA HERETIC"
            or record.get("gsq_rco") is not False or record.get("safetensors_directory") != path.stem
            or not isinstance(entry, dict) or entry.get("bytes") != record["size"]
            or not re.fullmatch("[0-9a-f]{64}", entry.get("sha256", ""))
            or not isinstance(entry.get("tensors"), int) or entry["tensors"] < 1):
        raise ValueError("Invalid Qwen4 NVFP4 export receipt")
    if "id" in record:
        if (record.get("sha256") != entry["sha256"] or record.get("container") != "gguf"
                or record.get("architecture") != "qwen4exp"):
            raise ValueError("Qwen4 NVFP4 serving index differs from receipt")
        return record
    # The catalog is polled every second. Defer reading the GGUF and retaining
    # tokenizer files until the first connection to a legacy result.
    if any(key in record for key in ("pipeline", "tokenizer", "layer_bytes", "container")):
        raise ValueError("Incomplete Qwen4 NVFP4 serving index")
    return dict(record, id=file_key(path), pipeline="portable-gsq-v1", container="gguf",
                architecture="qwen4exp", quality_mode="fast", sha256=entry["sha256"],
                legacy_nvfp4=True)


def _inventory(path):
    import sys
    from .project_paths import QUANT_TOOLS

    library = str(QUANT_TOOLS / "llama.cpp-b12977" / "gguf-py")
    if library not in sys.path:
        sys.path.insert(0, library)
    import gguf

    reader = gguf.GGUFReader(str(path))
    if reader.fields["general.architecture"].contents() != "qwen4exp":
        raise ValueError("Expected a Qwen4 text GGUF")
    return {t.name: dict(bytes=int(t.n_bytes), elements=int(t.n_elements)) for t in reader.tensors}


def serving_record(path, record):
    """Index the text GGUF at its final path, never the separate vision projector."""
    from . import quantization as q
    from .quant_portable_serving import metadata

    folder = path.with_suffix("")
    target = q.destination(path.stem, "NVFP4")
    stat = path.stat()
    entry = record["files"][path.name]
    if (record["safetensors_directory"] != folder.name or record["size"] != stat.st_size
            or stat.st_size != entry["bytes"] or path.resolve() != path or folder.resolve() != folder):
        raise ValueError("Invalid Qwen4 NVFP4 bundle")
    for asset in (*(folder/k for k in q.TOKEN_FILES), *(folder/"tokenizer-compat"/k for k in COMPAT)):
        if asset.resolve() != asset:
            raise ValueError("Linked Qwen4 tokenizer asset")
    if not (folder/"tokenizer-compat"/"tokenizer.json").is_file():
        raise FileNotFoundError(folder/"tokenizer-compat"/"tokenizer.json")
    cfg = json.loads((folder/"config.json").read_bytes())
    expected = _inventory(path)
    if (len(expected) != entry["tensors"] or "per_layer_token_embd.weight" not in expected
            or "output.weight" not in expected or cfg.get("model_type") != "qwen4_moe"):
        raise ValueError("Invalid Qwen4 NVFP4 tensor inventory")
    layout = metadata(expected, folder, cfg)
    if len(layout["layer_bytes"]) != cfg["text_config"]["num_hidden_layers"] + 2:
        raise ValueError("Expected Qwen4 decoder, NextN and output layers")
    bpw = 8 * sum(row["bytes"] for row in expected.values()) / sum(row["elements"] for row in expected.values())
    # Use the native GGUF catalog/decoder contract. The actual quantizer stays
    # identified by recipe and gsq_rco=False, independently of the serving format.
    result = dict(record, id=q.file_key(target, info=stat), pipeline="portable-gsq-v1",
                  container="gguf", architecture="qwen4exp", quality_mode="fast",
                  sha256=entry["sha256"], tokenizer=q.retain_tokenizer(folder), actual_bpw=bpw, **layout)
    result.pop("legacy_nvfp4", None)
    return result


def _verified(job, path):
    expected = job.state.get("completed_files", {}).get(path.name)
    if not expected:
        return False
    if not path.is_file() or path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
        raise ValueError(f"NVFP4 파일이 이전 기록과 다릅니다. {path}")
    return True


def _seal(job, path, **values):
    done = dict(job.state.get("completed_files", {}))
    done[path.name] = dict(bytes=path.stat().st_size, sha256=digest(path), **values)
    job.save("NVFP4 · "+path.name, completed_files=done)


def _publish(job, target):
    # On Windows rename fails when the destination exists. Only recognize a
    # previous rename of this exact job after verifying its recorded digests.
    from . import quant_resume

    items = job.state["publish_nvfp4"]
    for i, (name, files) in enumerate(items.items(), 1):
        if name != os.path.basename(name) or name in (".", ".."):
            raise ValueError(name)
        src, dst = job.folder/name, target/name
        if src.resolve() != src or dst.resolve() != dst:
            raise ValueError(name)
        if src.exists():
            if os.path.lexists(dst):
                raise FileExistsError(dst)
            src.rename(dst)
        elif not files or not all((dst/key).is_file() and digest(dst/key) == value for key, value in files.items()):
            raise ValueError(f"Cannot verify interrupted publication: {dst}")
        quant_resume.progress(phase="Save", done=i, total=len(items))
        print(f"NVFP4 · {dst}", flush=True)
    return True


def _bundle(store, cfg, job, compat, name, device, ids):
    import torch
    from . import disk_guard, quant_resume, qwen4_gguf
    from .qwen4_calibration import calibrate
    from .qwen4_pack import CHUNK, header, plan, raw, table_scale, write_shard

    groups = plan(store.entries, cfg["text_config"])
    layouts = [header(group) for group in groups]
    size = sum(n for _, n in layouts)
    # A retry overwrites only this job's unsealed partial outputs. Account for
    # their occupied bytes as well as its sealed shards in the free-space check.
    folder = job.folder/name
    if folder.resolve() != folder:
        raise ValueError(folder)
    paths = [job.path(name+".gguf"), job.path("mmproj-"+name+".gguf")]
    shards = [folder/f"model-{i:05d}-of-{len(groups):05d}.safetensors" for i in range(1, len(groups)+1)]
    existing = sum(p.stat().st_size for p in paths+shards if p.is_file() and p.resolve() == p)
    needed = 2*size + 3*1024**3 - existing
    if shutil.disk_usage(job.folder).free < needed:
        raise OSError(f"NVFP4 두 형식 저장에 약 {needed/1024**3:.1f} GiB 여유 공간이 필요합니다.")
    print(f"NVFP4 · {size/1024**3:.2f} GiB Safetensors + GGUF · {ids.numel():,} calibration tokens", flush=True)
    folder.mkdir(exist_ok=True)
    for path in folder.rglob("*"):
        if path.resolve() != path or (path.is_file() and path.stat().st_nlink != 1):
            raise ValueError(path)
    copy_compat(compat, folder)
    for asset in ASSETS:
        if (store.root/asset).is_file():
            shutil.copyfile(store.root/asset, folder/asset)
    config, hf = configs(cfg)
    _json(folder/"config.json", config)
    _json(folder/"hf_quant_config.json", hf)
    inputs = calibrate(store, job, ids, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    count = len(groups[0])
    total = count*2+len(inputs)*2
    scale = job.state.get("ple_scale")
    if scale is None:
        print("NVFP4 · PLE FP8 · measuring global scale", flush=True)
        scale = table_scale(groups[0], device, bytearray(CHUNK), total)
        job.save("PLE FP8", ple_scale=scale)

    def progress():
        nonlocal count
        count += 1
        quant_resume.progress(phase="Encode", done=count, total=total)

    index, dtypes = {}, Counter()
    for i, (group, (layout, _)) in enumerate(zip(groups, layouts, strict=True), 1):
        file = shards[i-1]
        index.update(dict.fromkeys(layout, file.name))
        dtypes.update(v["dtype"] for v in layout.values())
        if _verified(job, file):
            count += sum(op != "copy" for _, _, op, _ in group)
            continue
        print(f"NVFP4 · Safetensors {i}/{len(groups)}", flush=True)
        write_shard(file, group, layout, device, inputs, scale, progress)
        _seal(job, file)
    _json(folder/"model.safetensors.index.json", dict(metadata={"total_size": size}, weight_map=index))
    record = dict(model="qwen4-35b-a3b", profile="NVFP4", recipe=RECIPE, exporter="LORA HERETIC",
                  source=job.state["identity"]["source"], signature=store.signature, gsq_rco=False,
                  calibration=dict(dataset="mlabonne/harmless_alpaca", split="train", tokens=ids.numel(),
                                   shape=list(ids.shape), sha256=hashlib.sha256(raw(ids)).hexdigest(),
                                   method="BF16 layer amax / 2688, shared gate/up and independent down",
                                   activation_scales=inputs),
                  ple_scale=scale, dtypes=dict(dtypes), safetensors_bytes=size, safetensors_directory=name,
                  weights="NVFP4 E2M1 group 16 + E4M3 scales, PLE E4M3, remaining source tensors unchanged")
    _json(folder/"heretic-nvfp4.json", record)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for vision, path in enumerate(paths):
        disk_guard.check(job.folder)
        if not _verified(job, path):
            print(f"NVFP4 · {'vision' if vision else 'text + MTP'} → {path.name}", flush=True)
            tensors = qwen4_gguf.convert(folder, path, name, bool(vision))
            _seal(job, path, tensors=tensors)
        quant_resume.progress(phase="Verify", done=len(inputs)*3+1+vision, total=len(inputs)*3+2)
    side = job.path(name+".gguf.json")
    receipt = dict(**record, size=paths[0].stat().st_size, files=job.state["completed_files"])
    _json(side, serving_record(paths[0], receipt))
    manifest = {}
    for path in folder.rglob("*"):
        if path.is_file():
            sealed = job.state["completed_files"].get(path.name)
            manifest[path.relative_to(folder).as_posix()] = sealed["sha256"] if sealed else digest(path)
    publish = {name: manifest}
    for path in paths:
        publish[path.name] = {".": job.state["completed_files"][path.name]["sha256"]}
    publish[side.name] = {".": digest(side)}
    job.save("NVFP4 publish", publish_nvfp4=publish)


def export(source, name):
    from . import quant_resume, qwen4_runtime
    from .quantization import destination

    job = quant_resume.active
    if job is None:
        raise RuntimeError("NVFP4 requires a quantization session")
    folder = ROOT / source
    name = name[:-6] if name.upper().endswith("-NVFP4") else name
    name = name+"-NVFP4"
    target = destination(name, "NVFP4").parent
    target.mkdir(parents=True, exist_ok=True)
    if job.state.get("publish_nvfp4"):
        return _publish(job, target)
    for item in (name, name+".gguf", name+".gguf.json", "mmproj-"+name+".gguf"):
        if os.path.lexists(target/item):
            raise FileExistsError(f"같은 이름의 결과물이 있습니다. 다른 이름을 입력하세요. {target/item}")
    cfg = json.loads((folder/"config.json").read_bytes())
    if not supported(cfg):
        raise ValueError("Expected Qwen4-35B-A3B BF16")
    compat = compat_root(folder)
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    qwen4_runtime.activate(folder)
    from .trial_runtime import ensure_torch
    ensure_torch()
    import torch
    from . import qwen4_gguf
    from .layer_stream import Checkpoint
    from .qwen4_calibration import tokens
    from .qwen4_pack import raw

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Qwen4 NVFP4 보정에는 BF16 지원 CUDA GPU가 필요합니다.")
    qwen4_gguf.converter()
    store = Checkpoint(folder)
    ids = tokens(folder)
    fingerprint = hashlib.sha256(raw(ids))
    for key in COMPAT:
        fingerprint.update(digest(compat/"tokenizer-compat"/key).encode())
    job.bind(source, "NVFP4", name, store.signature, fingerprint.hexdigest(), job.folder, RECIPE, None)
    _bundle(store, cfg, job, compat, name, torch.device("cuda:0"), ids)
    return _publish(job, target)
