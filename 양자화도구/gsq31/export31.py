"""Port of the original 31B exporter. Stream one selected profile from indexed BF16."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import shutil
import os

from iq31 import *
from native31 import EXTRA, ISOLATED, encode_xs, encoder, importance, library
from heretic.quantization import TARGETS, RCO, MODELSIZE, MATRIXSIZE
from heretic.quant_budget import canonical, gguf_profile, WIDE_PROFILES, check_wide_plan
from heretic import quant_gemma as gemma
from heretic.trial_gguf import _attach, write_base


def report(done, total):
    print(f"GGUF {100*done/max(total,1):.1f}% · {done/2**30:.2f} / {total/2**30:.2f} GiB", flush=True)


def prepare(profile, name, target, plan=None, *, target_bpw=None):
    if plan is None:
        plan = json.loads((work/f'plan-{profile}.json').read_bytes())
    expected = TARGETS[profile] if target_bpw is None else target_bpw
    if plan['profile'] != profile or plan['target'] != expected:
        raise ValueError("잘못된 배분 계획입니다.")
    if plan.get("embedding_policy") == gemma.policy():
        gemma.validate(profile, plan["plan"], head=plan["embedding_type"],
                       floors=plan["projection_floors"])
    model = Gemma4Model(cfg, gguf.LlamaFileType.MOSTLY_BF16, target, model_name=name,
                        hparams=json.loads((cfg/'config.json').read_bytes()))
    model.prepare_tensors()
    model.prepare_metadata(vocab_only=False)
    writer = model.gguf_writer
    tensors, = writer.tensors
    source = {}
    for k in hdr:
        if not k.startswith(pre):
            continue
        filtered = model._source_tensor_names[k]
        key = model.map_tensor_name(filtered)
        if model.norm_shift(filtered) != 0 or key in source:
            raise ValueError(k)
        source[key] = k
    if set(tensors) != set(source) | {'rope_freqs.weight'} or len(source) != 832:
        raise ValueError("Unexpected Gemma 4 tensor mapping.")
    writer.kv_data[0]['general.file_type'].value = int(getattr(gguf.LlamaFileType,'MOSTLY_'+gguf_profile(profile)))
    writer.add_string('rco.profile',profile)
    if plan.get("embedding_policy") == gemma.policy():
        writer.add_string('rco.embedding_policy', gemma.policy())
        writer.add_string('rco.embedding_type', plan['embedding_type'])
    writer.add_string('gsq.source_signature',store.signature)
    writer.add_string('gsq.method','Activation-weighted lattice refinement and projection sensitivity')
    writer.add_string('rco.method','Projected assignment with exact byte-budget DP')
    writer.add_float32('rco.text_bpw',plan['payload_bpw'])
    writer.add_float32('rco.target_bpw',expected)
    for key, original in source.items():
        t = tensors[key]
        if tuple(t.shape) != store.entries[original].shape:
            raise ValueError(key)
        if t.dtype == Q.F32 and original not in plan['plan']:
            continue
        if t.dtype != Q.BF16 or len(t.shape) != 2:
            raise ValueError(original)
        t.dtype = Q[plan['plan'][original]]
        block, size = gguf.GGML_QUANT_SIZES[t.dtype]
        if t.shape[-1] % block:
            raise ValueError(key)
        t.nbytes = math.prod(t.shape)//block*size
    if sum(t.nbytes for t in tensors.values()) != plan['bytes']:
        raise ValueError("배분 계획과 실제 저장 크기가 다릅니다.")
    return writer, source, plan


def write_native(file, pool, reader, rows, cols, kind, h):
    weights = None if h is None else importance(h)
    if kind in ISOLATED:
        for start in range(0, rows, 1024):
            count = min(1024, rows-start)
            buf = reader.read(count*cols*2)
            if len(buf) != count*cols*2:
                raise EOFError("XS matrix")
            file.write(encode_xs(buf, count, cols, kind, weights))
        return
    convert = encoder(kind)
    block = max(1,min(2**21//cols, math.ceil(rows/10)))
    while rows:
        jobs = []
        for _ in range(10):
            if not rows:
                break
            count = min(block, rows)
            jobs.append(pool.submit(convert,reader.read(count*cols*2),count,cols,kind,1,weights))
            rows -= count
        for job in jobs:
            file.write(job.result())


def write_lattice(file, reader, entry, kind, axes, policy=None):
    x,h,z = axes
    rows,cols = entry.shape
    totals = torch.zeros(8,device=dev,dtype=torch.float64)
    joint = policy is not None and kind in (Q.IQ2_S, Q.IQ3_S)
    duel = not joint and compare_fast() and kind in (Q.IQ2_S,Q.IQ3_S)
    # Bound the expanded codebook by tile size even on wide MLP projections.
    from heretic.quant_measure import tile_size
    tile = tile_size(cols) if joint or duel else 1024
    iterations = []
    for start in range(0,rows,tile):
        count = min(tile,rows-start)
        buf = bytearray(reader.read(count*cols*2))
        chunk = torch.frombuffer(buf,dtype=bf).reshape(count,cols).to(dev)
        w = chunk.float()
        if joint:
            from heretic.quant_joint import encode
            y,raw,stats,steps = encode(w,h,z,2 if kind == Q.IQ2_S else 3,policy,
                                       validation=x[SAMPLES:])
            iterations.append(steps)
        else:
            y,raw,stats = cand(w,h,z,kind,validation=x[SAMPLES:] if duel else None)
        if start == 0:
            unpack_check(raw,y,kind)
        file.write(raw.cpu().numpy())
        if stats is not None:
            totals[:4] += stats[:4]
            if duel:
                totals[6:] += stats[4:]
        totals[4] += (x[SAMPLES:]@(y-w).to(bf).T).float().square().sum()
        totals[5] += (x[SAMPLES:]@chunk.T).float().square().sum()
    before,after,nrows,ncodes,numer,denom,native,custom_loss = totals.tolist()
    if not math.isfinite(after+numer+denom) or denom <= 0 or after > before*1.000001:
        raise ValueError("GSQ reconstruction error check failed.")
    result = dict(initial=before,final=after,rows=int(nrows),codes=int(ncodes),validation_nmse=numer/denom)
    if duel:
        result.update(native_rows=int(native),custom_rows=rows-int(native),custom_loss=custom_loss)
    if joint:
        result.update(choices=policy["choices"], requested_steps=policy["steps"],
                      tile_steps=iterations)
        if policy.get("fast_reference"):
            result.update(fast_reference=True, choices=2, requested_steps=GSQ_STEPS)
        elif policy.get("guard"):
            result.update(fast_rows=rows-int(nrows), guarded_rows=int(nrows),
                          changed_blocks=result.pop("codes"))
    return result


@torch.inference_mode()
def write_mix(file, profile, name, *, plan=None, reuse=None, target_bpw=None, tuning=None):
    writer, source, plan = prepare(profile,name,Path(file.name),plan,target_bpw=target_bpw)
    shared = {} if reuse is None else {t.name:t for t in gguf.GGUFReader(reuse).tensors}
    from heretic.quant_resume import encoder_progress
    progress = encoder_progress(file, plan, tuning)
    existing = progress[0]["offset"] if progress else 0
    output_dir = os.path.dirname(file.name) if isinstance(file.name, (str, os.PathLike)) else work
    if shutil.disk_usage(output_dir or work).free + existing < plan['bytes'] + 64*2**20:
        raise OSError("Not enough free space for GGUF.")
    _attach(writer,file,WriterState)
    writer.write_ti_data_to_file()
    writer.write_padding(file,file.tell())
    start = file.tell()
    last = 0
    current = None
    audit = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        if progress:
            audit.update(progress[0]["audit"])
        for index,(key,t) in enumerate(writer.tensors[0].items(), 1):
            pos = file.tell()
            if progress and index <= progress[0]["count"]:
                file.seek(pos+t.nbytes+(-t.nbytes % writer.data_alignment))
                if index == progress[0]["count"] and file.tell() != existing:
                    raise ValueError("Checkpoint GGUF header changed")
                continue
            # The second assignment only needs new codes for changed formats.
            # Copy after row refinement, so all common tensors are byte-identical.
            previous = shared.get(key)
            plain_head = key == "token_embd.weight" and plan.get("embedding_imatrix") is False
            if plain_head and "fast_variant" not in plan:
                # The type and byte count are unchanged. Never copy the weighted head.
                previous = None
            if previous is not None and source.get(key) in getattr(tuning, "reencode", ()):
                previous = None
            override = getattr(tuning, "overrides", {}).get(key)
            if override is not None:
                if override.kind != t.dtype or override.data.nbytes != t.nbytes:
                    raise ValueError("KL candidate tensor changed")
                file.write(memoryview(override.data).cast("B"))
            elif previous is not None and previous.tensor_type == t.dtype and previous.n_bytes == t.nbytes:
                raw = memoryview(previous.data).cast('B')
                for offset in range(0,len(raw),32*2**20):
                    file.write(raw[offset:offset+32*2**20])
                del raw
            elif key == 'rope_freqs.weight':
                file.write(np.asarray(t.tensor,dtype='<f4').tobytes())
            else:
                orig = source[key]
                entry = store.entries[orig]
                if t.dtype == Q.F32:
                    file.write(read(orig,'cpu').float().numpy())
                else:
                    i = 60 if orig==pre+'embed_tokens.weight' else int(orig.split('.')[3])
                    if i != current:
                        current = i
                        cache = {}
                        act = get_act(i)
                    tag = slot(orig)
                    if tag not in cache:
                        cache[tag] = imp_x(act,tag)
                    torch.cuda.manual_seed(int(hashlib.sha256(orig.encode()).hexdigest()[:8],16))
                    with entry.reader() as reader:
                        reader.seek(entry.offset)
                        if t.dtype in EXTRA or t.dtype == Q.Q3_K:
                            write_native(file,pool,reader,*entry.shape,t.dtype,None if plain_head else cache[tag][1])
                        else:
                            policy = (tuning.policy(orig, t.dtype.name) if tuning is not None
                                      and not (tuning.raw and plan.get("embedding_policy") == gemma.policy())
                                      and t.dtype in (Q.IQ2_S, Q.IQ3_S) else None)
                            audit[key] = write_lattice(file,reader,entry,t.dtype,cache[tag],policy)
            if file.tell()-pos != t.nbytes:
                raise IOError(f"Incomplete {key}")
            writer.write_padding(file,t.nbytes)
            if progress and t.dtype != Q.F32 and (index % 4 == 0 or time.monotonic()-last >= 3):
                progress[1](index, audit)
            if time.monotonic()-last >= 1:
                report(file.tell()-start,plan['bytes'])
                last = time.monotonic()
    file.truncate()
    suffix = "-alternative" if reuse is not None else ""
    if tuning is None:
        savejson(work/f'errors-{profile}{suffix}.json',audit)
    else:
        tuning.audit = audit
    report(plan['bytes'],plan['bytes'])
    return audit


def inspect(path, profile, *, target_bpw=None, existing_plan=None, decoder_floors=None):
    reader = gguf.GGUFReader(path)
    if profile in ("IQ2_S", "IQ2_M"):
        # Older IQ2_S exports predate the IQ2_M split. Only admit a missing
        # tag when preserving the complete tensor plan of a verified parent.
        tag = reader.fields.get("rco.profile")
        legacy = tag is None and profile == "IQ2_S" and existing_plan is not None
        if (reader.fields["general.file_type"].contents() != int(gguf.LlamaFileType.MOSTLY_IQ2_S)
                or (not legacy and (tag is None or canonical(tag.contents()) != profile))):
            raise ValueError(f"{profile} GGUF profile mismatch")
    types = Counter()
    weights = Counter()
    layers = [0]*61
    matrices = payload = elements = 0
    names = {}
    scales = {}
    for t in reader.tensors:
        kind = t.tensor_type
        types[kind.name] += 1
        if t.name.endswith('.scale'):
            scales[t.name] = float(t.data[0])
            if not math.isfinite(scales[t.name]) or scales[t.name] <= 0:
                raise ValueError(t.name)
        else:
            elements += int(t.n_elements)
            payload += int(t.n_bytes)
        if kind != Q.F32:
            matrices += int(t.n_bytes)
            names[t.name] = kind.name
            weights[kind.name] += int(t.n_elements)
        idx = int(t.name.split('.')[1]) if t.name.startswith("blk.") else 60
        layers[idx] += int(t.n_bytes)
        if t.name == 'token_embd.weight':
            lookup = int(t.n_bytes)
    if len(names)!=411 or elements!=MODELSIZE or len(reader.tensors)!=(1244 if profile=='NVFP4' else 833):
        raise ValueError("Unexpected exported GGUF layout.")
    if profile == 'NVFP4':
        if (types['NVFP4'] != 411 or scales.get('token_embd.scale')!=1 or
                set(scales)!={n.removesuffix('.weight')+'.scale' for n in names}):
            raise ValueError("Invalid NVFP4 tied embedding or scale table.")
    if existing_plan is not None:
        if names != existing_plan:
            raise ValueError("Refined tensor format differs from the verified GGUF")
    elif profile in WIDE_PROFILES and os.environ.get("HERETIC_GSQ_WIDE") == "1":
        expected = TARGETS[profile] if target_bpw is None else target_bpw
        if gemma.enabled(profile, expected):
            gemma.validate(profile, names, gguf=True, floors=decoder_floors)
        else:
            check_wide_plan(names, gguf=True)
    matrix_bpw = 8*matrices/MATRIXSIZE
    payload_bpw = 8*payload/elements
    actual = payload_bpw if profile in RCO else matrix_bpw
    target = TARGETS.get(profile) if target_bpw is None else target_bpw
    if target is not None and (abs(actual-target) >= .001 or (profile in RCO and actual > target)):
        raise ValueError(f"{profile} BPW {actual} ≠ {target}")
    print(f"{profile} · {actual:.5f} bpw · matrices {matrix_bpw:.5f} · payload {payload_bpw:.5f}")
    size = os.fstat(path.fileno()).st_size if hasattr(path,"fileno") else path.stat().st_size
    return dict(gguf_profile=gguf_profile(profile),target_bpw=target,actual_bpw=actual,
                matrix_bpw=matrix_bpw,payload_bpw=payload_bpw,
                file_bpw=8*size/elements,types=dict(types),plan=names,
                matrix_elements_by_type=dict(weights),
                weight_share_pct={k: 100*v/MATRIXSIZE for k,v in weights.items()},
                layer_bytes=layers,lookup=lookup)


def write_candidate(file, profile, name, *, plan=None, reuse=None, target_bpw=None, tuning=None):
    audit = {}
    if profile in RCO:
        audit = write_mix(file,profile,name,plan=plan,reuse=reuse,target_bpw=target_bpw,tuning=tuning)
    else:
        stream = SimpleNamespace(store=store,layers=range(60),cache=SimpleNamespace(safe_mode=False))
        write_base(stream,library(),file,profile,progress=report,export_name=name)
    file.flush()
    os.fsync(file.fileno())
    from heretic.quant_depth import depth_grid
    floors = (plan or {}).get("projection_floors")
    result = inspect(file,profile,target_bpw=target_bpw,
                     decoder_floors=floors if depth_grid(profile, floors) else None)
    if compare_fast() and (not tuning or tuning.raw):
        result["fast_encoder"] = {k:v for k,v in audit.items() if "native_rows" in v}
    return result
