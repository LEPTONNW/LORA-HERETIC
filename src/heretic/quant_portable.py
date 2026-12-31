# SPDX-License-Identifier: AGPL-3.0-or-later
"""Architecture-dispatched, resumable GGUF jobs for the quantization workbench."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os

import numpy as np

from . import disk_guard, quant_resume, quantization as q
from . import quant_portable_encode as codec, quant_portable_gguf as layout
from .layer_stream import Checkpoint


def digest(path):
    if path.resolve()!=path or path.stat().st_nlink!=1:
        raise ValueError("Unsafe GGUF path")
    with path.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def _publish(job, target, result, recovering=False):
    tmp = job.path("publish.part")
    path = target if target.exists() else tmp
    if digest(path)!=result["sha256"] or path.stat().st_size!=result["size"]:
        raise ValueError("Publication checksum mismatch")
    if path != target:
        tmp.rename(target)
    return q._publish_manifest(target,job.path("publish.partial.json"),result,recovering=recovering)


def _verify_refinement(job, tmp, expected):
    # The alternate slot can be halfway through a copy. Only inspect the last
    # accepted slot, or the completed row-only output being published.
    slot = job.state.get("portable_stages",{}).get("slot","publish.part")
    if slot not in ("publish.part","a.part"):
        raise ValueError("Invalid incumbent slot")
    if job.state.get("row_output_ready"):
        slot = "a.part"
    layout.verify(tmp if slot=="publish.part" else job.path(slot),expected)


def _header(model, gguf, profile, inventory, plan, job):
    writer = model.gguf_writer
    model.ftype = getattr(gguf.LlamaFileType,"MOSTLY_"+profile)
    for key,kind in plan.items():
        t = writer.tensors[0][key]
        original = inventory[key]
        t.nbytes = layout.size(gguf,original,kind)
        t.dtype = gguf.GGMLQuantizationType[kind]
        if kind=="NVFP4" and not hasattr(model,"original_names"):
            scale = key.removesuffix(".weight")+".scale"
            count = t.shape[0] if len(t.shape)==3 else 1
            if scale in writer.tensors[0]:
                raise ValueError(f"Unexpected existing quantization scale {scale}")
            writer.add_tensor(scale,np.ones(count,dtype=np.float32))
    model.prepare_metadata(vocab_only=False)
    if profile=="NVFP4":
        from .nvfp4_modes import write_mode
        write_mode(writer, job.state.get("nvfp4_mode"),
                   [key for key, kind in plan.items() if kind == "NVFP4"])
    out = job.path("header.bin")
    try:
        writer.write_header_to_file(path=out)
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for stream in writer.fout:
            writer.write_padding(stream,stream.tell())
    finally:
        writer.close()
    return out.read_bytes()


def _write(fp, key, info, fmt, inputs, mode, work):
    if info.dtype==fmt:
        if type(info.tensor).__name__=="LazyChunkedTensor":
            info.tensor.tofile(fp)
        else:
            layout.eager(info.tensor).tofile(fp)
        return
    seed = codec.seed_for(key)
    cols = info.shape[-1]
    batch = min(1024,max(16,(1<<20)//cols))
    count = 0
    for matrix in layout.matrices(info):
        for i in range(0,len(matrix),batch):
            if count % 32==0:
                disk_guard.check(work)
            data = codec.encode(matrix[i:i+batch],inputs,fmt,mode,seed+count)
            data.tofile(fp)
            count += 1


def _encode(model, gguf, inventory, plan, names, paths, profile, mode, job, work):
    header = _header(model,gguf,profile,inventory,plan,job)
    writer = model.gguf_writer
    expected = {k:dict(shape=list(map(int,v.shape)),type=v.dtype.name,bytes=int(v.nbytes))
                for k,v in writer.tensors[0].items()}
    header_id = hashlib.sha256(header).hexdigest()
    partial = job.path("publish.part")
    state = job.state.get("encoded",{})
    if state and state["header"]!=header_id:
        raise ValueError("GGUF layout changed since the checkpoint")
    if job.state.get("encoded_complete"):
        return expected
    count = state.get("count",0)
    pos = state.get("pos",len(header))
    checksum = hashlib.sha256()
    with partial.open("r+b" if partial.exists() else "w+b") as fp:
        if state:
            if fp.read(len(header))!=header:
                raise ValueError("Invalid partial header")
            checksum.update(header)
            while fp.tell()<pos:
                part = fp.read(min(8<<20,pos-fp.tell()))
                if not part:
                    raise EOFError("Truncated quantization checkpoint")
                checksum.update(part)
            if checksum.hexdigest()!=state["sha256"]:
                raise ValueError("Incomplete GGUF checkpoint")
        else:
            fp.write(header)
            checksum.update(header)
        fp.truncate(pos)
        for index,(key,tensor) in enumerate(writer.tensors[0].items(),1):
            if index<=count:
                continue
            disk_guard.check(partial)
            origin = inventory.get(key,tensor)
            if origin.dtype!=tensor.dtype:
                inputs,source = codec.moments(names.get(key,()),paths,origin.shape[-1],codec.seed_for(key))
                if source=="activations":
                    inputs,_ = codec.aligned(model,key,inputs,codec.seed_for(key))
            else:
                inputs = None
            start = fp.tell()
            _write(fp,key,origin,tensor.dtype,inputs,mode,work)
            if fp.tell()-start != tensor.nbytes:
                raise ValueError(f"Incomplete tensor {key}")
            writer.write_padding(fp,fp.tell())
            end = fp.tell()
            fp.seek(start)
            while fp.tell()<end:
                part = fp.read(min(end-fp.tell(),8<<20))
                if not part:
                    raise EOFError(key)
                checksum.update(part)
            if index%8==0 or end-pos>=128<<20 or index==len(expected):
                fp.flush()
                os.fsync(fp.fileno())
                job.save("encode",encoded=dict(header=header_id,count=index,pos=end,sha256=checksum.hexdigest()))
                pos=end
            quant_resume.progress(phase="Encode",done=index,total=len(expected))
            if index==1 or index%10==0 or index==len(expected):
                print(f"GGUF · {index}/{len(expected)} · {key} · {tensor.dtype.name}",flush=True)
    layout.verify(partial,expected)
    if digest(partial)!=checksum.hexdigest():
        raise ValueError("GGUF payload checksum mismatch")
    job.save("verify",encoded_complete=True)
    return expected


def _run_job(folder, store, cfg, model, gguf, work, source, profile, name, job, target,
             mode, percent, fresh, prior, save_mode, target_bpw, protect_ara, token_id):
    from .quant_portable_capture import capture
    from .quant_refine_mix import MODES
    aliases = getattr(model,"original_names",{})
    archive = hasattr(model,"original_names")
    inventory = {k:copy.copy(t) for k,t in model.gguf_writer.tensors[0].items()}
    names = layout.origins(model,store)
    print(f"GGUF · {model.gguf_writer.arch} · {len(inventory)} tensors · {profile} · {mode}",flush=True)
    refining = mode in MODES
    if prior:
        path, saved = q.resolve_model(prior["id"])
        if prior!=saved or digest(path)!=prior["sha256"]:
            raise ValueError("The parent GGUF changed after selection")
    if profile in (*q.RCO,"GSQ") or prior:
        paths,cal = capture(folder,store,work,token_id,mode,percent,job)
    else:
        paths,cal = {},dict(available=False,reason="Fixed precision")
    if not cal["available"]:
        print("GGUF · "+str(cal["reason"])+" · no activation measurements",flush=True)
    budget = target_bpw if target_bpw is not None else q.TARGETS.get(profile)
    if refining:
        plan = {k:prior["tensors"][k]["type"] for k in inventory}
        budget = prior["target_bpw"]
        details = prior.get("allocation",{})
    elif job.state.get("portable_plan"):
        plan,details = job.state["portable_plan"],job.state["allocation"]
    else:
        rows = {}
        if profile in (*q.RCO,"GSQ"):
            for phase in (["fast",mode] if mode!="fast" else ["fast"]):
                rows = codec.measure(gguf,inventory,names,paths,work,phase,job,
                                     fresh=fresh,repairing=bool(prior),aliases=aliases,model=model)
            if profile=="GSQ":
                print(f"GSQ · sensitivity cache {len(rows)}/{len(rows)} · {work}",flush=True)
                return dict(sensitivity=len(rows),capture=cal)
        quant_resume.progress(phase="Alloc",done=0,total=1)
        plan,details = codec.plan(gguf,inventory,rows,profile,budget,mode,aliases)
        job.save("allocation",portable_plan=plan,allocation=details)
        quant_resume.progress(phase="Alloc",done=1,total=1)
    if not any(plan[k]!=v.dtype.name for k,v in inventory.items()):
        raise ValueError("No floating-point matrix with a GGML-compatible row width was found")
    from .quant_storage import reserve
    size = sum(layout.size(gguf, inventory[k], kind) for k, kind in plan.items())
    reserve(job, name, profile, size * (1 if mode == "fast" else 2) + 2 * 2**30 - job.free_slots())
    target = q.destination(name, profile)
    if prior and job.state.get("output_dir"):
        save_mode = "separate"
    tmp = job.path("publish.part")
    if refining:
        # Refinement starts at the selected GGUF bytes, not a new first-pass encoding.
        if not job.state.get("encoded_complete"):
            from .quant_portable_eval import _copy
            _copy(path,tmp)
            if digest(tmp)!=prior["sha256"]:
                raise ValueError("Refinement input checksum mismatch")
            job.save("verify",encoded_complete=True)
        expected = copy.deepcopy(prior["tensors"])
        _verify_refinement(job,tmp,expected)
    else:
        expected = _encode(model,gguf,inventory,plan,names,paths,profile,mode,job,work)
        plan = dict(plan)
    quant_resume.progress(phase="Verify",done=0,total=1)
    from .quant_portable_eval import optimize
    quality,history = optimize(folder,store,model,inventory,names,paths,work,tmp,plan,job,
                               cal,mode,percent,protect_ara,token_id,prior)
    for key,kind in plan.items():
        if kind!=expected[key]["type"]:
            expected[key]=dict(expected[key],type=kind,bytes=layout.size(gguf,inventory[key],kind))
    layout.verify(tmp,expected)
    quant_resume.progress(phase="Verify",done=1,total=1)
    elements = sum(math.prod(t["shape"]) for t in expected.values())
    actual = sum(t["bytes"] for t in expected.values())*8/elements
    result = dict(pipeline=layout.RECIPE,model=cfg.get("model_type") or model.gguf_writer.arch,
                  container="heretic" if archive else "gguf",architecture=model.gguf_writer.arch,
                  source=source,profile=profile,name=name,signature=store.signature,tokenizer=token_id,
                  quality_mode=mode,gsq_percent=percent,sha256=digest(tmp),size=tmp.stat().st_size,
                  actual_bpw=actual,target_bpw=budget,manual_bpw=target_bpw is not None,
                  quality=quality,tensors=expected,allocation=details,calibration=cal,
                  optimization=history,protect_ara=protect_ara)
    from .quant_portable_serving import source_fingerprint
    if source_fingerprint(folder)!=job.state["source_assets"]:
        raise ValueError("Tokenizer assets changed during conversion")
    result["source_assets"]=job.state["source_assets"]
    if profile=="NVFP4" and job.state.get("nvfp4_mode"):
        result["nvfp4_mode"]=job.state["nvfp4_mode"]
    if not archive:
        from .quant_portable_serving import metadata
        if q.retain_tokenizer(folder)!=token_id:
            raise ValueError("Tokenizer changed during export")
        result.update(metadata(expected,folder,cfg))
    if prior:
        result["repair"]=dict(previous_id=prior["id"], save_mode=save_mode)
    print(f"GGUF · actual {actual:.6f} bpw including auxiliary tensors",flush=True)
    if archive:
        print("Heretic GGUF · restore via python -m heretic.quant_portable_format FILE.gguf NEW_FOLDER",flush=True)
    if prior and save_mode=="replace" and not quality:
        result["repair"]["save_mode"]="separate"
        result["save_decision"]=dict(mode="separate",reason="No comparable output distribution")
        print("HERETIC-SAVED-SEPARATE",flush=True)
    elif prior and save_mode=="replace":
        from .quant_selection import portable_improved, replacement_allowed
        passed = portable_improved(prior.get("quality"),quality)
        result["repair"]["comparison"] = dict(previous=prior.get("quality"),
            candidate=quality,meets_quality_gate=passed,accepted=passed)
        if not replacement_allowed(result,prior["id"]):
            from .quant_decision import final
            return final(job,result)
    quant_resume.progress(phase="Save",done=0,total=1)
    job.save("manifest",publication=result)
    return _publish(job,target,result)


def run(source, profile, name, *, fresh, prior, save_mode, mode, percent, target_bpw, protect_ara):
    folder = q.ROOT / source
    if mode in q.REFINE_MODES and not prior:
        raise ValueError("ARA 원본과 반복 품질개선 대상 GGUF를 먼저 선택하세요.")
    if (prior is None and save_mode is not None) or (prior is not None and save_mode not in ("replace","separate")):
        raise ValueError("Invalid parent/save mode")
    job = quant_resume.active
    target = None
    if profile!="GSQ":
        name = q.output_name(name,mode)
        if mode in q.REFINE_MODES:
            name = (job.state["identity"]["name"] if job and job.state.get("identity")
                    else q.refine_target(name,profile).stem)
        target = q.destination(name,profile)
        if not (job and job.state.get("publication")) and (os.path.lexists(target) or os.path.lexists(target.with_suffix(".gguf.json"))):
            raise FileExistsError(target)
        target.parent.mkdir(parents=True,exist_ok=True)
    if not job:
        raise RuntimeError("A quantization session is required")
    cfg = json.loads((folder/"config.json").read_bytes())
    store = Checkpoint(folder)
    token_id = q.tokenizer_hash(folder)
    if prior and (prior.get("pipeline")!=layout.RECIPE or prior["source"]!=source or
                  prior["profile"]!=profile or prior["signature"]!=store.signature or prior["tokenizer"]!=token_id):
        raise ValueError("GGUF source/model/tokenizer no longer matches")
    from .quant_portable_serving import source_fingerprint
    assets = source_fingerprint(folder)
    work = q.CACHE/layout.RECIPE/hashlib.sha256((store.signature+assets).encode()).hexdigest()
    if work.resolve()!=work:
        raise ValueError("Invalid portable cache")
    work.mkdir(parents=True,exist_ok=True)
    if prior and prior.get("source_assets",assets)!=assets:
        raise ValueError("Tokenizer assets changed since the parent export")
    job.state.update(ara_protection=protect_ara,source_assets=assets)
    job.bind(source,profile,name,store.signature,token_id,work,layout.RECIPE,prior["id"] if prior else None)
    if job.state.get("publication"):
        return _publish(job,target,job.state["publication"],recovering=True)
    codec.setup(folder,store,work)
    gguf = layout.converter()[0]
    model = layout.prepare(folder,store,cfg,job.path("header.bin"),name or folder.name)
    try:
        return _run_job(folder,store,cfg,model,gguf,work,source,profile,name,job,target,
                        mode,percent,fresh,prior,save_mode,target_bpw,protect_ara,token_id)
    finally:
        model.gguf_writer.close()
