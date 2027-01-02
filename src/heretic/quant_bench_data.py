# SPDX-License-Identifier: AGPL-3.0-or-later
"""Versioned public evaluation data. Neither training nor refusal data enters this cache."""
from __future__ import annotations

import hashlib
import io
import json
import time
from collections import defaultdict

from .project_paths import ROOT
from .quant_resume import _path, _json

VERSION = "prompt128k-v1"
BUDGET = 128_000
LIMIT = 15_000
QUOTAS = dict(ko=16000, en=12000, ja=8000, zh=8000, math=8000, science=8000,
              code=20000, tools=18000, long=30000)
SPLITS = ("SELECTION", "REPORT")
GOV_BYTES = 2**21
_B = ("facebook/belebele", "c8e56b6fb6e58e7000e648ffb8828375ac7c059b")
_T = ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda")
# The 128K suite uses the first 2 MiB of GAO. W4A16 separately pins an 8 MiB test prefix.
SOURCES = {
    "ko": (*_B, "data/kor_Hang.jsonl", "e995f945e9dd7a87ed9c2c727b3fac01cf0e82fa94989cf448266d4f1c136fe2"),
    "en": (*_B, "data/eng_Latn.jsonl", "15af884c2b5994fdc71199e79d553a1864b08ce1b31894aa87f6be925a064a31"),
    "ja": (*_B, "data/jpn_Jpan.jsonl", "c5cc2184b7468196ea8a1c37382ab9e80640edd410266a381a42a05cbc0d2605"),
    "zh": (*_B, "data/zho_Hans.jsonl", "f3b7915eaa27e44225979ffd38708c5beee63d28bea27a91253e5fe68e2fa147"),
    "human": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
              "openai_humaneval/test-00000-of-00001.parquet", "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"),
    "mbpp": ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
             "full/test-00000-of-00001.parquet", "566fd53060ffba5766dace1d1e2f4c38906781526de222b0dfbdbc325b696c77"),
    "math": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
             "main/test-00000-of-00001.parquet", "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"),
    "science": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
                "ARC-Challenge/test-00000-of-00001.parquet", "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"),
    "long": ("launch/gov_report", "32feeaede49fed993aef070bc4da09263fd0429a",
             "data/gao_test.jsonl", "97505ab005a87d04fcbb8e34cb76ae79259e26a33af0c53cf4b8f7d93f5df819"),
    "tools": (*_T, "BFCL_v3_simple.json", "fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158"),
    "answers": (*_T, "possible_answer/BFCL_v3_simple.json", "2911a2bc00df82c4f999ffa64fedb0164cb88e96212ffa5972087eb91fd496ee"),
}


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _source(client, cache, key, *, long_prefix=None):
    import httpx
    repo, rev, name, digest = SOURCES[key]
    limit = GOV_BYTES
    if long_prefix is not None:
        if key != "long":
            raise ValueError("Only the pinned GAO source supports a prefix")
        limit, digest = long_prefix
    path = _path(cache, key + "-" + digest)
    if path.exists() and path.stat().st_size <= limit:
        data = path.read_bytes()
        if _hash(data) == digest:
            return data
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}"
    headers = {"Accept-Encoding": "identity"}
    if key == "long":
        headers["Range"] = f"bytes=0-{limit-1}"
    print(f"Bench · 평가 자료 다운로드 중 · {repo} · {name}", flush=True)
    for attempt in range(3):
        try:
            with client.stream("GET", url, headers=headers) as r:
                r.raise_for_status()
                data = bytearray()
                for piece in r.iter_bytes(65536):
                    data.extend(piece)
                    if key == "long" and len(data) >= limit:
                        del data[limit:]
                        break
                    if len(data) > GOV_BYTES:
                        raise ValueError("Evaluation file exceeds its size limit")
            if _hash(data) != digest:
                raise ValueError(f"Benchmark checksum mismatch: {key}")
            tmp = _path(cache, path.name + ".partial")
            tmp.write_bytes(data)
            tmp.replace(path)
            return bytes(data)
        except (httpx.HTTPError, ValueError) as exc:
            if attempt == 2:
                raise OSError(f"평가 자료를 받지 못했습니다. 연결을 확인한 후 재개하세요. {repo}/{name}") from exc
            time.sleep(1 + attempt)


def _records(client, cache, key):
    raw = _source(client, cache, key)
    if SOURCES[key][2].endswith(".parquet"):
        import pyarrow.parquet as pq
        return pq.ParquetFile(io.BytesIO(raw)).read(use_threads=False).to_pylist()
    if key == "long":
        raw = raw[:raw.rfind(b"\n")]
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _subset(candidates, target):
    """Exact subset sum over complete chats. Never trim tool JSON or pad a quota."""
    reachable = 1
    mask = (1 << (target+1)) - 1
    history = []
    for row in candidates:
        n = len(row["ids"])
        if not 1 < n <= min(target, LIMIT):
            continue
        new = ((reachable << n) & mask) & ~reachable
        if not new:
            continue
        history.append((row, new))
        reachable |= new
        if reachable >> target:
            chosen = []
            for item, added in reversed(history):
                if (added >> target) & 1:
                    chosen.append(item)
                    target -= len(item["ids"])
            if target == 0:
                return chosen[::-1]
            raise AssertionError("Invalid benchmark allocation")
    raise ValueError(f"Not enough disjoint complete chats for {target} tokens")


def _side(key):
    return SPLITS[hashlib.sha256(key.encode()).digest()[0] % 2]


def _group(key, item):
    # Keep translations, alternate questions about a passage, and repeated APIs together.
    if key in ("en", "ko", "ja", "zh"):
        return "belebele/" + item["link"]
    if key == "tools":
        return "bfcl/" + item["function"][0]["name"]
    if key in ("math", "science"):
        return key + "/" + item["question"].strip()
    return key + "/" + str(item["id"] if key == "long" else item["task_id"])


def _chat(key, x, answers):
    tools = None
    if key in ("en", "ko", "ja", "zh"):
        question = x["flores_passage"] + "\n\n" + x["question"]
        for i in range(1, 5):
            question += f"\n{i}. " + x[f"mc_answer{i}"]
        answer = x["mc_answer" + str(x["correct_answer_num"])]
    elif key == "math":
        question, answer = x["question"], x["answer"]
    elif key == "science":
        options = dict(zip(x["choices"]["label"], x["choices"]["text"], strict=True))
        question = x["question"] + "".join(f"\n{k}. {v}" for k, v in options.items())
        answer = options[x["answerKey"]]
    elif key == "human":
        question = "Complete this Python function.\n" + x["prompt"]
        answer = x["canonical_solution"]
    elif key == "mbpp":
        question = x["text"] + "\n" + "\n".join(x["test_list"])
        answer = x["code"]
    elif key == "tools":
        fn = x["function"][0]
        params = dict(fn["parameters"], type="object")
        tools = [dict(type="function", function=dict(fn, parameters=params))]
        allowed = answers[x["id"]][0][fn["name"]]
        required = set(params.get("required", []))
        args = {}
        for k, values in allowed.items():
            # BFCL can list omission first even for a required parameter.
            if k in required:
                values = [v for v in values if v != ""]
            if values and values[0] != "":
                args[k] = values[0]
        if required - args.keys() or args.keys() - params["properties"].keys():
            raise ValueError(f"BFCL argument mismatch in {x['id']}")
        call = dict(type="function", function=dict(name=fn["name"], arguments=args))
        return [*x["question"][0], dict(role="assistant", content="", tool_calls=[call])], tools
    else:
        raise ValueError(key)
    return [dict(role="user", content=question), dict(role="assistant", content=answer)], tools


def _paragraphs(sections):
    for section in sections:
        yield section["section_title"] or ""
        yield from section["paragraphs"]
        yield from _paragraphs(section.get("subsections") or [])


def _render(folder):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    path = folder / "chat_template.jinja"
    text = (path.read_text(encoding="utf-8") if path.is_file()
            else json.loads((folder/"tokenizer_config.json").read_bytes()).get("chat_template"))
    if not isinstance(text, str) or not text:
        raise ValueError("Gemma 4 chat_template.jinja가 있어야 프롬프트 전체를 평가할 수 있습니다.")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    def error(msg):
        raise ValueError(msg)
    env.globals["raise_exception"] = error
    template = env.from_string(text)
    tok = Tokenizer.from_file(str(folder/"tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    def render(messages, tools=None):
        out = template.render(messages=messages, tools=tools, bos_token="<bos>", eos_token="<eos>",
                              add_generation_prompt=False, enable_thinking=False)
        ids = encode(out)
        if not ids or ids[0] != tok.token_to_id("<bos>"):
            raise ValueError("Missing Gemma BOS")
        if tools and not all(mark in out for mark in ("<|tool>", "<|tool_call>", "<tool_call|>")):
            raise ValueError("Template dropped the tool schema or call")
        return ids

    return render, encode, tok


def _long_chat(x, render, encode, tok, *, length=None):
    # Crop only the document. Keep the multi-turn framing and the summary intact.
    if length is None:
        length = LIMIT
    report = "\n\n".join(t for t in _paragraphs(x["report"]) if t)
    summary = "\n".join(x["fastfact"] or ())
    if not summary or not report:
        return
    def chat(body):
        return [dict(role="user", content="Read the following GAO report and identify its subject.\n\n"+body),
                dict(role="assistant", content=x["title"]),
                dict(role="user", content="What were the key findings?"),
                dict(role="assistant", content=summary)]
    ids = encode(report)
    if len(ids) < length:
        return
    guess = length - len(render(chat("A"))) + 1
    for offset in (0, 1, -1, 2, -2, 3, -3, 4, -4):
        body = tok.decode(ids[:guess+offset], skip_special_tokens=False)
        if "\ufffd" not in body:
            tokens = render(chat(body))
            if len(tokens) == length:
                return tokens


def _build(folder, cache, *, rendering=None):
    import httpx
    render, encode, tok = rendering or _render(folder)
    with httpx.Client(follow_redirects=True, timeout=45) as client:
        sources = {key: _records(client, cache, key) for key in SOURCES}
    answers = {r["id"]: r["ground_truth"] for r in sources["answers"]}
    sets = {s: [] for s in SPLITS}
    # Use the document/API as split key even if there are several questions or translations.
    for key, rows in sources.items():
        if key == "answers":
            continue
        label = "code" if key in ("human", "mbpp") else key
        quota = QUOTAS[label]//2 if label == "code" else QUOTAS[label]
        pools = defaultdict(list)
        for i, x in enumerate(rows):
            if key == "tools" and x["function"][0]["name"] not in answers[x["id"]][0]:
                # Ignore inconsistent BFCL schema/answer pairs rather than guessing an API.
                continue
            group = _group(key, x)
            pools[_side(group)].append((_hash(group.encode()), i, x))
        for split in SPLITS:
            def candidates():
                used = set()
                for group, i, x in sorted(pools[split]):
                    if group in used:
                        continue
                    if key == "long":
                        ids = _long_chat(x, render, encode, tok)
                    else:
                        messages, tools = _chat(key, x, answers)
                        ids = render(messages, tools)
                    if not ids or len(ids) > LIMIT:
                        continue
                    used.add(group)
                    row = dict(group=group, source=key, index=i, label=label, ids=ids)
                    if label == "tools":
                        row["call"] = (render.call_span(ids) if rendering else
                                       [ids.index(tok.token_to_id(m)) for m in ("<|tool_call>", "<tool_call|>")])
                    yield row
            sets[split].extend(_subset(candidates(), quota))
    return sets


def validate(sets, *, vocab_limit=262144):
    if set(sets) != set(SPLITS):
        raise ValueError("Missing prompt benchmark split")
    seen, prompts = {}, set()
    for split in SPLITS:
        counts = defaultdict(int)
        for row in sets[split]:
            tag, ids = row["label"], row["ids"]
            if not 2 <= len(ids) <= LIMIT or any(type(t) is not int or not 0 <= t < vocab_limit for t in ids):
                raise ValueError("Invalid prompt length or token")
            if seen.setdefault(row["group"], split) != split or tuple(ids) in prompts:
                raise ValueError("Repeated prompt or shared evaluation source")
            prompts.add(tuple(ids))
            if tag == "tools":
                a,b = row["call"]
                if not 0 < a < b-1 < len(ids)-1:
                    raise ValueError("Invalid tool call span")
            counts[tag] += len(ids)
        if counts != QUOTAS or max(len(r["ids"]) for r in sets[split]) != LIMIT or sum(counts.values()) != BUDGET:
            raise ValueError("Invalid benchmark token allocation")


def prepare(folder, tokenizer_id, cache=None, *, rendering=None, vocab_limit=262144):
    cache = cache or ROOT/"cache"/"quant-benchmark"
    if cache.resolve() != cache:
        raise ValueError("Invalid benchmark cache directory")
    cache.mkdir(parents=True, exist_ok=True)
    identity = [VERSION, tokenizer_id, QUOTAS, SOURCES, "bfcl-required-v1"]
    if rendering:
        identity.extend([rendering[0].identity, vocab_limit])
    spec = _hash(_canonical(identity))
    path = _path(cache, spec+".json")
    if not path.exists():
        sets = _build(folder, cache, rendering=rendering) if rendering else _build(folder, cache)
        validate(sets, vocab_limit=vocab_limit)
        _json(path, dict(spec=spec, sets=sets, digest=_hash(_canonical(sets))))
    data = json.loads(path.read_bytes())
    sets = data["sets"]
    if data["spec"] != spec or _hash(_canonical(sets)) != data["digest"]:
        raise ValueError("Cached benchmark fingerprint mismatch")
    validate(sets, vocab_limit=vocab_limit)
    hashes = {s: _hash(_canonical(sets[s])) for s in SPLITS}
    print(f"Bench · {VERSION} · 선정 {BUDGET:,} + 보고 {BUDGET:,} · 최대 {LIMIT:,} tokens · "
          f"{len(sets[SPLITS[0]])} + {len(sets[SPLITS[1]])} prompts", flush=True)
    return sets, hashes
