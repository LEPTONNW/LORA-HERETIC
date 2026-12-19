# SPDX-License-Identifier: AGPL-3.0-or-later
"""Calibration and a fixed development set. Only the quotas come from the benchmark."""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np

from . import quant_bench_data as bench
from .quant_refine_mix import MODES, RECIPE, STRIDE

# A transport unit holds two independent short chats, or one fifth of a long
# chat. Units keep exact token proportions and constant teacher cache offsets.
UNIT = 2000
SHORT = UNIT // 2
LONG_UNITS = 5
EXTENT = bench.BUDGET // UNIT
UNITS = 4 * EXTENT
GUARD = bench.BUDGET // 2
LANG = dict(ko="kor_Hang", en="general", ja="jpn_Jpan", zh="cmn_Hani")
CONTINUE = dict(ko="다음 글의 뒷부분을 이어 써 줘.", ja="次の文章の続きを書いてください。",
                zh="请续写下面的文章。", en="Continue the passage.",
                math="Continue the mathematical explanation.",
                science="Complete this science text.", code="Complete the following source code.")
MARK = "<unk>"


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def _domains():
    return [k for k,n in bench.QUOTAS.items() for _ in range(n//UNIT)]


def _order(steps):
    """Reserve held-out rows by source, beyond the usual 4M sensitivity prefix."""
    from .quant_plus_mix import _cycle, schedule as original
    from .quant_sources import CODE
    code = _cycle({k: v[0] for k,v in CODE.items()})
    web = ("general", "science", "engineering", "math")
    count = Counter()
    def source(k):
        i = count[k]
        count[k] += 1
        if k == "code":
            return code[i%len(code)]
        if k in ("long", "tools"):
            return web[i%len(web)]
        return LANG.get(k,k)

    held = [source(k) for k in _domains()]
    train = [source(k) for k in _domains() * (steps*4) for _ in range(2)]
    prefix = Counter(original(4000))
    used = Counter(train)
    order = []
    indices, valid = {}, {}
    for key in sorted(used):
        start = len(order)
        n = max(used[key], prefix[key])
        order.extend([key]*(n+held.count(key)))
        pivot = start+prefix[key]
        valid[key] = iter(range(pivot, pivot+held.count(key)))
        indices[key] = iter([*range(start,pivot), *range(pivot+held.count(key),len(order))])
    return order, [next(indices[k]) for k in train], [next(valid[k]) for k in held]


def _fill(frame, pieces, marker):
    parts = iter(pieces)
    ids = []
    for t in frame:
        if t == marker:
            ids.extend(next(parts))
        else:
            ids.append(t)
    if next(parts, None) is not None:
        raise ValueError("Missing calibration field")
    return ids


def _chat(render, marker, label, raw, serial, held, *, python=None):
    """Fill exact-length source spans inside complete tokenizer-rendered turns."""
    def user(text):
        return dict(role="user", content=text)
    def answer(text):
        return dict(role="assistant", content=text)

    n = len(raw)*SHORT
    if label == "long":
        # One continuous multi-document context. Retrieve an early excerpt
        # after the final document. The source documents are never executed.
        target = 1 + serial % min(3,len(raw))
        question = ("Read the numbered archive entries." if held else "Read the following numbered documents.")
        question += "".join(f"\n\n[{i+1}]\n{MARK}" for i in range(len(raw)))
        request = (f"Quote the beginning of entry {target}." if held else
                   f"Repeat the beginning of document {target} verbatim.")
        frame = render([user(question), answer(str(len(raw))+" documents received."),
                        user(request), answer(MARK)])
        quote = 96
        left = n-len(frame)+len(raw)+1-quote
        parts = [row[:left//len(raw)+int(i < left%len(raw))] for i,row in enumerate(raw)]
        parts.append(parts[target-1][:quote])
    elif label == "tools":
        # Schema and call are training examples only. No external tool is run.
        names = (("store_excerpt", "save_record") if held else
                 ("index_document", "archive_passage", "tag_record", "catalog_article"))
        fn = names[serial%len(names)]
        ref = int.from_bytes(hashlib.sha256(raw[0]).digest()[:4],"little")
        args = {"record_id":ref, "collection":("research","education","technical")[serial%3]}
        if serial%2:
            args["review"] = bool(serial%4 == 1)
        props = dict(record_id=dict(type="integer",description="Document identifier"),
                     collection=dict(type="string",description="Destination collection"),
                     review=dict(type="boolean",description="Request editorial review"))
        schema = dict(name=fn,description="Store metadata for an article.",
                      parameters=dict(type="object",properties=props,required=["record_id","collection"]))
        request = f"Use {fn} for this text with the following arguments.\n{json.dumps(args)}\n{MARK}"
        call = dict(type="function", function=dict(name=fn,arguments=args))
        frame = render([user(request),dict(answer(""),tool_calls=[call])],
                       [dict(type="function",function=schema)])
        parts = [raw[0][:n-len(frame)+1]]
    else:
        # Retain real code as the answer, including a middle-span recovery task.
        if python is not None:
            from .quant_refine_mix import _tasks
            text = python.decode(raw[0].tolist(),skip_special_tokens=False)
            kind = ("implementation","explanation","debug")[serial%3]
            for _,prompt,target in _tasks(text,"Python",kind):
                if MARK in prompt or MARK in target:
                    continue
                frame = render([user(f"Source context\n{MARK}\n{prompt}"),answer(target)])
                context = n-len(frame)+1
                if context >= 128:
                    # Do not include the solution twice in the source context.
                    excerpt = text.split(target,1)[0]
                    ids = python.encode(excerpt,add_special_tokens=False).ids
                    if len(ids)>=context:
                        return _fill(frame,[ids[:context]],marker)
        if label == "code" and serial%2:
            frame = render([user(f"Restore the missing source lines.\n{MARK}\n<missing>\n{MARK}"),
                            answer(MARK)])
            length = n-len(frame)+3
            parts = [raw[0][:350],raw[0][510:length],raw[0][350:510]]
        else:
            frame = render([user(CONTINUE[label]+"\n"+MARK), answer(MARK)])
            length = n-len(frame)+2
            cut = int(length*(.55,.7,.85)[serial%3])
            parts = [raw[0][:cut],raw[0][cut:length]]
    ids = _fill(frame,parts,marker)
    if len(ids)!=n or any(len(p)==0 for p in parts):
        raise ValueError(f"Invalid rendered {label} length")
    return list(map(int,ids))


def _rows(render, marker, raw, indices, *, held, order, tok):
    cursor = 0
    serial = Counter()
    for _ in range(1 if held else len(indices)//(bench.BUDGET//SHORT)):
        for label, quota in bench.QUOTAS.items():
            length = quota//2 if held else quota
            width = (length if held else LONG_UNITS*UNIT) if label=="long" else SHORT
            if length%width:
                raise ValueError("Inexact chat quota")
            for _ in range(length//width):
                subset = indices[cursor:cursor+width//SHORT]
                rows = raw[subset]
                cursor += width//SHORT
                python = tok if order is not None and order[subset[0]]=="Python" else None
                yield dict(label=label,ids=_chat(render,marker,label,rows,serial[label],held,python=python))
                serial[label] += 1
    if cursor != len(indices):
        raise ValueError("Incomplete calibration source coverage")


def _positions(n, index):
    # Stratify across the complete prompt and the answer. Never predict
    # across a chat boundary. Cover both ends even in tool-only answers.
    if n == SHORT:
        return np.linspace(0,n-2,62+index%2,dtype="<i4")
    return np.concatenate([np.linspace(i,i+UNIT-1-int(i+UNIT==n),UNIT//STRIDE,dtype="<i4")
                           for i in range(0,n,UNIT)])


def prepare(folder, raw, train, held, steps, order=None):
    render, _, tok = bench._render(folder)
    marker = tok.token_to_id(MARK)
    if marker is None or set(train) & set(held) or len(set(train+held)) != len(train)+len(held):
        raise ValueError("Invalid calibration split")
    guard = list(_rows(render,marker,raw,held,held=True,order=order,tok=tok))
    size = steps*UNITS
    ids = np.empty((size,UNIT),dtype="<i4")
    pos = np.empty_like(ids)
    seg = np.empty_like(ids)
    used = np.empty((size,UNIT),dtype=bool)
    offset = 0
    seen = {hashlib.sha256(np.asarray(r["ids"],dtype="<i4")).digest() for r in guard}
    if len(seen)!=len(guard):
        raise ValueError("Repeated development chat")
    for row in _rows(render,marker,raw,train,held=False,order=order,tok=tok):
        tokens = np.asarray(row["ids"],dtype="<i4")
        digest = hashlib.sha256(tokens).digest()
        if digest in seen:
            raise ValueError("Repeated calibration chat")
        seen.add(digest)
        n = len(tokens)
        sl = slice(offset, offset+n)
        ids.ravel()[sl] = tokens
        pos.ravel()[sl] = np.arange(n)
        seg.ravel()[sl] = offset//SHORT%2 if n==SHORT else 0
        mask = used.ravel()[sl]
        mask[:] = False
        mask[_positions(n,offset//SHORT)] = True
        offset += n
    if offset != ids.size or not (used.sum(1)==UNIT//STRIDE).all():
        raise ValueError("Incomplete full-span KL mask")
    scored = np.nonzero(used)[1].reshape(size,-1).astype("<i4")
    return (ids,pos,seg,scored),guard


def build(folder, cache, tokenizer_id, steps):
    from .quant_plus_mix import collect_mix
    from .quant_sources import CODE, LANG as LANGS
    if steps not in MODES.values() or cache.resolve()!=cache:
        raise ValueError("Invalid aligned refinement request")
    cache.mkdir(parents=True,exist_ok=True)
    order,train,held = _order(steps)
    raw, _, _, _, origin, _, _ = collect_mix(folder,cache,tokenizer_id,len(order),"Refine",
                                             unique_refine=True,source_order=order)
    print("Refine · 전체 프롬프트 보정 · 장문 10,000 · 도구 호출 · 고정 검증 64,000",flush=True)
    data,guard = prepare(folder,raw,train,held,steps,order)
    digest = hashlib.sha256()
    for a in data:
        digest.update(memoryview(a).cast("B"))
    counts = Counter(order[i] for i in train)
    # Source counts describe the sampled slots. Framing replaces part of each slot.
    code = sum(counts[k] for k in CODE)*SHORT
    lang = sum(counts[k] for k in LANGS)*SHORT
    tokens = data[0].size
    info = dict(recipe=RECIPE,tokenizer=tokenizer_id,sha256=digest.hexdigest(),
                source_sha256=hashlib.sha256(raw[train]).hexdigest(),sources=origin,
                tokens_per_window=UNIT,tokens=tokens,distinct_windows=len(data[0]),
                windows=dict(Counter(_domains()*4*steps)),languages=dict(counts),
                tasks=dict(short_chats=steps*392,long_chats=steps*12,tool_chats=steps*72),
                web_tokens=tokens-code-lang,stack_tokens=code,local_tokens=0,fineweb2_tokens=lang,
                group_tokens={k:4*n for k,n in bench.QUOTAS.items()},
                guard=dict(tokens=GUARD,sha256=_digest(guard),source_sha256=hashlib.sha256(raw[held]).hexdigest(),
                           group_tokens={k:n//2 for k,n in bench.QUOTAS.items()}))
    return data, info, guard


def schedule(info, steps):
    labels = _domains()*4*steps
    if (steps not in MODES.values() or info["tokens"]!=steps*UNITS*UNIT
            or info["tokens_per_window"]!=UNIT or info["windows"]!=dict(Counter(labels))
            or info["group_tokens"]!={k:4*n for k,n in bench.QUOTAS.items()}
            or info["guard"]["tokens"]!=GUARD):
        raise ValueError("Invalid aligned refinement schedule")
    batches = [list(range(i,i+UNITS)) for i in range(0,len(labels),UNITS)]
    return dict(version=9,sha256=info["sha256"],batches=batches,domains=labels,iq_batches=batches,
                position_stride=STRIDE,rolling=True,epochs=1,cache_windows=EXTENT,updates_per_step=1,
                guard_sha256=info["guard"]["sha256"],long_units=LONG_UNITS)
