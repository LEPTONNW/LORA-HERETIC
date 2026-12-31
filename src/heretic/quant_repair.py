# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rebuild only a TUI-approved local artifact. Source weights are always BF16."""
from __future__ import annotations

import ctypes as C
import hashlib
import http.client
import json
import math
import os
import re
from contextlib import ExitStack
from uuid import uuid4

from . import quantization as q


def _idle(key):
    conn = http.client.HTTPConnection("127.0.0.1", 18761, timeout=3)
    try:
        conn.request("GET", "/api/health")
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError("웹 서버 상태 확인 실패")
        state = json.loads(response.read(8192))
        if state.get("app") != "heretic-trial-chat" or state.get("busy") or state.get("loaded") or state.get("gguf") == key:
            raise RuntimeError("웹에서 GPU를 해제한 뒤 다시 시도하세요.")
    except ConnectionRefusedError:
        pass
    finally:
        conn.close()


def _approved_pair(key, receipt):
    path, meta = q.resolve_model(key)
    side = path.with_suffix(".gguf.json")
    stored_profile = (q.OLD_IQ2_M if meta["profile"] == "IQ2_M" and path.parent.name == q.OLD_IQ2_M
                      else meta["profile"])
    if ((path.is_relative_to(q.QUANTIZATION) and q.destination(path.stem, stored_profile, local=True) != path) or
            any(p.resolve() != p or not q.plain(p) or p.stat().st_nlink != 1 for p in (path, side)) or
            hashlib.sha256(side.read_bytes()).hexdigest() != receipt):
        raise ValueError("승인한 GGUF나 JSON이 변경되었거나 일반 파일이 아닙니다.")
    return path, side, meta


def _dispose_pair(path, side, receipt, identities):
    # Open both objects exclusively before marking either for deletion. Do not
    # follow reparse points. A busy file makes the entire operation fail closed.
    from ctypes import wintypes as W
    api = C.WinDLL("kernel32", use_last_error=True)
    create = api.CreateFileW
    create.argtypes = (W.LPCWSTR,W.DWORD,W.DWORD,W.LPVOID,W.DWORD,W.DWORD,W.HANDLE)
    create.restype = W.HANDLE
    class Info(C.Structure):
        _fields_ = [("attrs",W.DWORD), ("created",W.FILETIME), ("accessed",W.FILETIME),
                    ("written",W.FILETIME), ("volume",W.DWORD), ("size_hi",W.DWORD),
                    ("size_lo",W.DWORD), ("links",W.DWORD), ("index_hi",W.DWORD), ("index_lo",W.DWORD)]
    api.GetFileInformationByHandle.argtypes = (W.HANDLE,C.POINTER(Info))
    dispose = api.SetFileInformationByHandle
    dispose.argtypes = (W.HANDLE,C.c_int,C.c_void_p,W.DWORD)
    dispose.restype = W.BOOL
    api.CloseHandle.argtypes = (W.HANDLE,)
    with ExitStack() as stack:
        handles = []
        for p, identity in zip((path, side),identities, strict=True):
            handle = create(str(p), 0x80010000, 0, None, 3, 0x00200000, None)
            if handle == W.HANDLE(-1).value:
                raise C.WinError(C.get_last_error())
            stack.callback(api.CloseHandle, handle)
            info = Info()
            if not api.GetFileInformationByHandle(handle,C.byref(info)):
                raise C.WinError(C.get_last_error())
            if (info.attrs & 0x410 or info.links != 1 or
                    (info.index_hi << 32 | info.index_lo) != identity[1] or
                    (info.size_hi << 32 | info.size_lo) != identity[2]):
                raise ValueError("GGUF 또는 JSON이 교체되어 기존 파일을 보존합니다.")
            handles.append(handle)
        data = C.create_string_buffer(4*1024**2+1)
        read = W.DWORD()
        api.ReadFile.argtypes = (W.HANDLE, W.LPVOID, W.DWORD, C.POINTER(W.DWORD), W.LPVOID)
        if not api.ReadFile(handles[1], data, len(data), C.byref(read), None):
            raise C.WinError(C.get_last_error())
        if hashlib.sha256(data.raw[:read.value]).hexdigest() != receipt:
            raise ValueError("승인한 JSON이 변경되었습니다.")
        changed = []
        try:
            for handle in handles:
                flag = W.BOOL(True)
                if not dispose(handle, 4, C.byref(flag), C.sizeof(flag)):
                    raise C.WinError(C.get_last_error())
                changed.append(handle)
        except BaseException:
            for handle in changed:
                flag = W.BOOL(False)
                dispose(handle, 4, C.byref(flag), C.sizeof(flag))
            raise
    if os.path.lexists(path) or os.path.lexists(side):
        raise OSError("기존 파일 삭제를 완료하지 못했습니다.")


def _has_kl(meta):
    quality = meta.get("quality") or {}
    value = (quality.get("metrics") or {}).get("kl_divergence")
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def rebuild(key, receipt, name, *, fresh=False, save_mode, target_bpw=None, quality_mode="fast", gsq_percent=None):
    if save_mode not in ("replace", "separate"):
        raise ValueError("재양자화 저장 방식을 확인하세요.")
    path, side, meta = _approved_pair(key, receipt)
    if save_mode == "replace" and not path.is_relative_to(q.QUANTIZATION):
        print("HERETIC-SAVED-SEPARATE", flush=True)
        save_mode = "separate"
    # Cross-preset jobs never get authority to retire their input. This also
    # covers legacy files without a recorded preset and old resume arguments.
    if save_mode == "replace" and meta.get("quality_mode") != quality_mode:
        save_mode = "separate"
        print("GGUF · 다른 품질 모드 또는 구버전 · 기존 파일 보존 및 별도 저장", flush=True)
    portable = meta.get("pipeline") == "portable-gsq-v1"
    if save_mode == "replace" and portable and not _has_kl(meta):
        save_mode = "separate"
        print("GGUF · 기존 KL 측정값 없음 · 기존 파일 보존 및 별도 저장", flush=True)
    expected = (q.TARGETS.get(meta["profile"]) if target_bpw is None
                else q.parse_bpw(meta["profile"], target_bpw))
    _idle(key)
    identities = [(p.stat().st_dev, p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns)
                  for p in (path, side)]
    name = q.output_name(name, quality_mode, repair_stem=path.stem)
    target = q.destination(name, meta["profile"])
    if target == path:
        raise ValueError("새 GGUF에는 다른 파일 이름이 필요합니다.")
    if save_mode == "separate":
        print(f"기존 GGUF와 JSON 유지 · 새 파일로 저장 · {target.name}", flush=True)
    result = q.run(meta["source"], meta["profile"], name, prior=meta, fresh=fresh, quality_mode=quality_mode, gsq_percent=gsq_percent, target_bpw=target_bpw,
                   save_mode=save_mode)
    if result is None:
        return False
    target = q.destination(name, meta["profile"])
    if not target.is_relative_to(q.QUANTIZATION):
        save_mode = "separate"
    if result.get("save_decision", {}).get("mode") == "separate":
        save_mode = "separate"
    if save_mode == "replace":
        _idle(key)
    if _approved_pair(key, receipt)[:2] != (path, side):
        raise ValueError("재양자화 도중 기존 경로가 변경되었습니다.")
    if identities != [(p.stat().st_dev,p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns)
                       for p in (path, side)]:
        raise ValueError("재양자화 도중 기존 파일이 변경되었습니다.")
    fresh, report = q.resolve_model(result["id"])
    from .quant_selection import replacement_allowed
    # Missing evaluator data is valid ONLY for explicitly separate portable
    # artifacts. Malformed metrics and all replacement requests fail closed.
    unevaluated = (save_mode == "separate" and portable and report.get("pipeline") == "portable-gsq-v1"
                   and "quality" in report and report["quality"] is None)
    if (fresh != target or fresh == path or report != result or
            report["target_bpw"] != expected or report["manual_bpw"] != (target_bpw is not None) or
            report["repair"]["save_mode"] != save_mode or report["repair"]["previous_id"] != key or
            not (unevaluated or _has_kl(report))):
        raise ValueError("새 결과물 또는 KL 기록 불일치. 기존 파일을 보존합니다.")
    if save_mode == "separate":
        print(f"기존 GGUF와 JSON 유지 · 별도 저장 완료 · {fresh.name}", flush=True)
        return True
    if (meta.get("quality_mode") != quality_mode or report.get("quality_mode") != quality_mode
            or (portable and report["repair"]["comparison"]["previous"] != meta["quality"])
            or not replacement_allowed(report, key)):
        raise ValueError("교체 기준을 확인할 수 없습니다. 기존 파일을 보존합니다.")
    with fresh.open('rb'), fresh.with_suffix(".gguf.json").open('rb'):
        _dispose_pair(path, side, receipt, identities)
    print(f"기존 GGUF와 JSON 영구 삭제 완료 · {path.name}", flush=True)
    return True


def _paths(work, prior):
    previous = prior.get("repair", {}).get("cache_id")
    if previous is not None and not re.fullmatch("[0-9a-f]{32}", previous):
        raise ValueError("Invalid sensitivity cache id")
    prev = work/"repairs"/previous if previous else work
    if (prev.resolve() != prev or not (prev/"sensitivity.json").is_file()
            or (prev != work and (work/"sensitivity.json").is_file()
                and (prev/"sensitivity.json").stat().st_mtime_ns < (work/"sensitivity.json").stat().st_mtime_ns)):
        prev = work
    dest = work/"repairs"/uuid4().hex
    if dest.resolve() != dest:
        raise ValueError("Invalid repair directory")
    dest.mkdir(parents=True)
    return prev, dest


def _historical_ranks(work, prior, names):
    """A pre-upgrade cache can inform priority, never supply new activations or losses."""
    info = prior.get("repair", {})
    key = prior.get("calibration", {}).get("cache_id", info.get("previous_cache"))
    sub = info.get("cache_id")
    roots = ([q.CACHE/key] if isinstance(key,str) and re.fullmatch("[a-f0-9]{64}",key)
             else [p for p in q.CACHE.iterdir() if re.fullmatch("[a-f0-9]{64}",p.name)])
    found = []
    for root in roots:
        if root == work or root.resolve() != root:
            continue
        path = root/"repairs"/sub if sub else root
        try:
            if path.resolve() != path or not (path/"sensitivity.json").is_file():
                continue
            if json.loads((root/"capture.json").read_bytes())["signature"] == prior["signature"]:
                found.append(path)
        except (OSError, KeyError, ValueError):
            continue
    if len(found)!=1:
        return {}, None
    try:
        table = json.loads((found[0]/"sensitivity.json").read_bytes())
        def score(r):
            fmt = prior["plan"][names[r["name"]]]
            record = r["types"].get(fmt)
            if not record:
                raise KeyError(fmt)
            return record.get("validation",record["train"])
        by_loss = sorted(table,key=score)
        if len(by_loss)==411:
            return {r["name"]:i/410 for i,r in enumerate(by_loss)}, found[0].name
    except (OSError,ValueError,KeyError,TypeError):
        pass
    return {}, None


def _served_error(iq, tensor, scale, key, rows, activations):
    """Measure the saved block codes, including formats absent from the RCO grid."""
    import numpy as np
    import torch
    height, cols = iq.hdr[key]["shape"]
    # Match sample_w's eight contiguous, stratified output-row runs.
    span = rows//8
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
    packed = tensor.data.reshape(height,-1)
    runs = []
    for j in range(8):
        first = int(rng.integers(j*height//8,(j+1)*height//8-span+1))
        runs.append(packed[first:first+span])
    restored = _unpack(np.concatenate(runs),tensor.tensor_type,(rows,cols),scale)
    source = iq.sample_w(key,rows)
    x = activations[iq.slot(key)].to(iq.bf)
    y = (x @ source.to(iq.bf).T).float()
    mse = (x @ (restored-source).to(iq.bf).T).float().square().mean(1)
    denom = y.square().mean(1).clamp_min(1.e-20)
    power = denom[:iq.SAMPLES].mean().clamp_min(1.e-14)
    loss = (mse/(denom+.025*power)).clamp(max=4)
    return dict(nmse=float(mse[:iq.SAMPLES].mean()/power),train=float(loss[:iq.SAMPLES].mean()),
                validation=float(loss[iq.SAMPLES:].mean()))


def rescan(work, prior, reused, baseline, *, fresh=False, target_bpw=None):
    import torch
    import dense31 as d
    import iq31 as iq

    profile = prior["profile"]
    capture = json.loads((work/"capture.json").read_bytes())
    if capture["signature"] != prior["signature"] or capture["signature"] != d.store.signature:
        raise ValueError("민감도 캐시의 원본 모델이 다릅니다.")
    prev, dest = _paths(work, {} if fresh else prior)
    drift = {}
    last = 0.
    for layer in baseline["layers"]:
        error = layer["selection_hidden_state_nmse"]
        drift[layer["layer"]] = max(0.,error-last)/max(error,.0001)
        last = error
    original = json.loads((prev/"sensitivity.json").read_bytes())
    if len(original) != 411 or len({r['name'] for r in original}) != 411:
        raise ValueError("Incomplete sensitivity table")
    converter = d.Gemma4Model(d.cfg, d.gguf.LlamaFileType.MOSTLY_BF16, dest/"layout.gguf",
                             hparams=json.loads((d.cfg/'config.json').read_bytes()))
    converter.prepare_tensors()
    names = {r["name"]: converter.map_tensor_name(converter._source_tensor_names[r["name"]])
             for r in original}
    if set(names.values()) != set(prior["plan"]):
        raise ValueError("기존 411개 행렬의 형식 기록이 원본과 맞지 않습니다.")
    ranks, legacy = ({}, None) if fresh else _historical_ranks(work, prior, names)
    if legacy:
        print(f"GSQ · 이전 민감도 순위 참고 · {legacy[:12]} · 새 보정값으로 계산",flush=True)
    old, _ = q.resolve_model(prior["id"])
    reader = d.gguf.GGUFReader(old)
    tensors = {t.name:t for t in reader.tensors}
    def actual(r, act):
        key = r["name"]
        name = names[key]
        t = tensors[name]
        unit = (float(tensors[name.removesuffix(".weight")+".scale"].data.reshape(-1)[0])
                if t.tensor_type.name == "NVFP4" else 1.)
        return _served_error(iq,t,unit,key,r["rows"],act)

    layer, measured = None, {}
    for r in original:
        name = names[r["name"]]
        fmt = prior["plan"][name]
        if tensors[name].tensor_type.name != fmt:
            raise ValueError(f"기존 GGUF와 JSON의 형식이 다릅니다. {name}")
        if layer != r["layer"]:
            layer = r["layer"]
            act = iq.get_act(layer)
            print(f"GSQ · saved GGUF {layer+1}/61",flush=True)
        # Evaluate actual saved codes, including any previous row refinement.
        # The allocator's original candidate estimates stay separate.
        measured[name] = actual(r,act)
        r["types"].setdefault(fmt,measured[name])
    # Only development estimates and selection activations inform the plan.
    def rank(r):
        t = r["types"]
        current = measured[names[r["name"]]]
        delta = max(0., current["train"]-t["Q8_0"]["train"])
        val = current.get("validation",current["train"])
        base = current["nmse"]*.2 + current["train"]*.3 + val*.5 + delta
        factor = 1. + .25*ranks.get(r["name"],0.) + drift.get(r["layer"],0.)
        return base * factor * r["influence"] * (r["n"]/44040192)**.7

    selected = {r["name"] for r in sorted(original, key=rank, reverse=True)[:83]}
    refined, details = [], []
    print(f"GSQ · {'기존 측정 참고' if reused else '전체 측정 후 정밀 측정'} · {len(selected)}/411", flush=True)
    layer = None
    with torch.inference_mode():
        for r in original:
            key, i = r["name"], r["layer"]
            if key not in selected:
                refined.append(r)
                continue
            if layer != i:
                layer, act, axes = i, iq.get_act(i), {}
            branch = iq.slot(key)
            if branch not in axes:
                axes[branch] = iq.imp_x(act,branch)
            count = min(d.hdr[key]["shape"][0]//8*8, q.MAX_REPAIR_ROWS, int(r["rows"])*2)
            torch.manual_seed(int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
            rec = iq.sensitive(key, iq.sample_w(key,count), axes[branch])
            rec.update(layer=i,branch=branch,influence=r["influence"])
            refined.append(rec)
            fmt = prior["plan"][names[key]]
            served = actual(rec,act)
            if fmt not in rec["types"]:
                rec["types"][fmt] = served
            details.append(dict(name=names[key], previous_format=fmt,
                                previous_rows=r["rows"], rows=count, previous_nmse=r["types"][fmt]["nmse"],
                                current_nmse=rec["types"][fmt]["nmse"], saved_gguf_nmse=served["nmse"]))
            print(f"GSQ · {len(details)}/{len(selected)} · {names[key]} · {count} rows", flush=True)
    d.savejson(dest/"sensitivity.json", refined)
    if profile in q.RCO:
        # The original capture and original plans stay immutable. The allocator
        # binds its input/output directory once, when imported by this job.
        d.work = dest
        try:
            import allocate31
            target = q.TARGETS[profile] if target_bpw is None else target_bpw
            allocate31.solve(profile, target, drift=drift)
        finally:
            d.work = work
    return dest, dict(previous_id=prior["id"], cache_id=dest.name, previous_cache=prev.name,
                      previous_sensitivity_available=reused or bool(ranks), remeasured=details,
                      previous_ranking_cache=legacy,
                      reused_matrices=len(original)-len(selected) if reused else 0,
                      initial_full_scan=not reused, loop_count=q.loop_count(prior["id"]))


def _scale_candidates(raw, fmt, x, decoded, h, device):
    """Keep GGML codes fixed and fit their group scales to measured input power."""
    import torch
    import numpy as np
    data = torch.from_numpy(raw.copy()).to(device)
    group = 16 if fmt == "NVFP4" else 32
    num = (x * decoded * h).reshape(-1,group).sum(1)
    den = (decoded.square() * h).reshape(-1,group).sum(1)
    ratio = torch.where(den > 0, num/den.clamp_min(1e-30), 1.).clamp(.90,1.1)
    if fmt == "NVFP4":
        # Positive E4M3 subscales. Search the two adjacent codes as well as the original.
        def value(code):
            e, m = code // 8, (code % 8).float()
            return torch.where(e == 0, m / 512., (1. + m/8.)*torch.exp2(e.float()-7.))
        old = data[:,:4].reshape(-1).long()
        target = value(old)*ratio
        best = old
        for delta in (-1,1):
            test = (old+delta).clamp(0,126)
            best = torch.where((value(test)-target).abs() < (value(best)-target).abs(), test, best)
        data[:,:4] = best.reshape(-1,4).byte()
    else:
        # Q4_0, Q5_0 and Q8_0 store the FP16 block scale first.
        scale = data[:,:2].contiguous().view(torch.float16).reshape(-1)
        data[:,:2] = (scale.float()*ratio).half().view(torch.uint8).view(-1,2)
    return np.ascontiguousarray(data.cpu().numpy())


def _unpack(data, kind, shape, scale, *, device=None):
    import torch
    import numpy as np
    import dense31 as d
    from native31 import library
    suffix = kind.name.lower().removesuffix('_k') + ('_K' if kind.name.endswith('_K') else '')
    fn = getattr(library(), 'dequantize_row_' + suffix)
    fn.argtypes = (C.c_void_p,C.c_void_p,C.c_int64)
    fn.restype = None
    values = np.empty(shape,dtype=np.float32)
    fn(data.ctypes.data,values.ctypes.data,values.size)
    return torch.from_numpy(values).to(d.dev if device is None else device).mul_(scale)


def _candidate(raw, kind, original, baseline, h, z, scale, profile):
    import iq31 as iq
    from native31 import encoder, importance
    if kind.name in ("Q4_0","Q5_0","Q8_0","NVFP4"):
        return _scale_candidates(raw,kind.name,original,baseline,h,original.device)
    if kind.name.endswith("_K"):
        # Fixed profiles were encoded without channel importance. For an RCO
        # profile the first encoding already used h, so try tempered weights.
        weights = importance(h.sqrt() if profile in q.RCO else h)
        data = memoryview(original.bfloat16().cpu().contiguous().view(iq.torch.uint8).numpy()).cast("B")
        return encoder(kind)(data,*original.shape,kind,scale,weights).reshape(raw.shape)
    if kind.name in ("IQ1_S","IQ1_M","IQ2_XXS","IQ2_XS","IQ3_XXS","IQ4_XS"):
        from native31 import candidate
        _, encoded, _ = candidate(original,h.sqrt(),kind,True)
    else:
        from quality_data31 import REFIT_STEPS
        _, encoded, _ = iq.cand(original,h,z,kind,steps=REFIT_STEPS)
    return encoded.cpu().contiguous().numpy().reshape(raw.shape)


def refine(path, profile, report, *, shared=None, reencoded=()):
    """Operate on the unpublished candidate only. Keep rows with lower GSQ loss."""
    import torch
    import dense31 as d
    import iq31 as iq
    import numpy as np
    from .quant_resume import active as job
    from .quant_guard import VERSION
    strict = bool(job and job.state.get("quality_policy") == VERSION)
    reader = d.gguf.GGUFReader(path, mode="r+")
    tensors = {t.name:t for t in reader.tensors}
    converter = d.Gemma4Model(d.cfg, d.gguf.LlamaFileType.MOSTLY_BF16, d.work/"layout.gguf",
                             hparams=json.loads((d.cfg/'config.json').read_bytes()))
    converter.prepare_tensors()
    keys = {converter.map_tensor_name(converter._source_tensor_names[k]): k
            for k in d.store.entries if k.startswith(d.pre)}
    layer = None
    with torch.inference_mode():
        for number, info in enumerate(report["remeasured"],1):
            name = info["name"]
            tensor, key = tensors[name], keys[name]
            kind = tensor.tensor_type
            if report.get("compare_embedding") and name == "token_embd.weight":
                # The full-model head comparison owns these rows, including on replay.
                info.update(new_format=kind.name, accepted_rows=0, method="Fast embedding comparison")
                continue
            if shared and key not in reencoded and shared[name]["new_format"] == kind.name:
                info.update(shared[name])
                continue
            scale = (float(tensors[name.removesuffix(".weight")+".scale"].data.reshape(-1)[0])
                     if kind.name == "NVFP4" else 1.)
            block, size = d.gguf.GGML_QUANT_SIZES[kind]
            entry = d.store.entries[key]
            rows, cols = entry.shape
            i = int(name.split('.')[1]) if name.startswith('blk.') else 60
            if layer != i:
                layer, act, axes = i, iq.get_act(i), {}
            branch = iq.slot(key)
            if branch not in axes:
                axes[branch] = iq.imp_x(act,branch)
            x, h, z = axes[branch]
            check = x[iq.SAMPLES:]
            data = tensor.data.reshape(rows,cols//block,size)
            accepted, before, after = 0, 0., 0.
            dev_before, dev_after = 0., 0.
            torch.cuda.manual_seed(int(hashlib.sha256((key+report["previous_id"]).encode()).hexdigest()[:8],16))
            with entry.reader() as file:
                file.seek(entry.offset)
                for start in range(0,rows,512):
                    n = min(512,rows-start)
                    original = torch.frombuffer(bytearray(file.read(n*cols*2)),dtype=d.bf).view(n,cols).to(d.dev).float()
                    raw = data[start:start+n].reshape(-1,size)
                    if not raw.flags.c_contiguous:
                        raise ValueError("Non-contiguous GGUF matrix")
                    baseline = _unpack(raw,kind,original.shape,scale)
                    alt = _candidate(raw,kind,original,baseline,h,z,scale,profile)
                    improved = _unpack(alt,kind,original.shape,scale)
                    lo = iq.loss(baseline,original,z,h)
                    hi = iq.loss(improved,original,z,h)
                    if not torch.isfinite(lo).all() or not torch.isfinite(hi).all():
                        raise ValueError(f"Non-finite GSQ loss: {name}")
                    def risk(decoded):
                        return ((decoded-original).to(iq.bf) @ check.T).float().square().mean(1)
                    old_risk, new_risk = risk(baseline), risk(improved)
                    if not torch.isfinite(old_risk).all() or not torch.isfinite(new_risk).all():
                        raise ValueError(f"Non-finite development loss: {name}")
                    if strict:
                        power = (original.to(iq.bf) @ check.T).float().square().mean(1)
                        keep = (hi < lo) & (power > 0) & (new_risk < old_risk)
                    else:
                        keep = (hi < lo) & (new_risk <= old_risk)
                    use = keep.cpu().numpy()
                    data[start:start+n][use] = alt.reshape(n,-1,size)[use]
                    accepted += int(np.count_nonzero(use))
                    before += float(lo.sum())
                    after += float(torch.where(keep,hi,lo).sum())
                    dev_before += float(old_risk.sum())
                    dev_after += float(torch.where(keep,new_risk,old_risk).sum())
            info.update(new_format=kind.name,accepted_rows=accepted,loss_before=before,loss_after=after,
                        development_mse_before=dev_before/rows,development_mse_after=dev_after/rows)
            print(f"GSQ · {number}/{len(report['remeasured'])} · {name} · {accepted}/{rows}",flush=True)
    reader.data.flush()
