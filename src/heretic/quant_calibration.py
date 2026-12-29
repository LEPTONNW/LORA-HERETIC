# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic calibration for joint refinement and full-coverage KL."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections import Counter
from urllib.parse import urlsplit

import numpy as np

from .project_paths import ROOT
from .quant_plus import (DATASET, LENGTH, REVISION, SHARD, UNIQUE_RECIPE, JOINT_WINDOWS,
                         _RemoteShard, downloading)
from .quant_resume import _path

RECIPE = "fineweb-mix-v1"
LEGACY_STACK = "fineweb-stack-v2"
PUBLIC = "fineweb-stack-v3"
ALIGNED = "fineweb-stack-chat-v4"
LARGE = "fineweb-stack-chat-4m-v5"
CHAT_LENGTH = 128
CHAT_PREFIX = 40
SENSITIVITY = "fineweb-stack-sensitivity-1024-v1"
FAST_MIX = "fineweb-stack-sensitivity-chat-1024-v2"
# The web and code token files have not changed since v2. Only the mix
# assembled in memory changed, so share the existing per-source caches.
SOURCE_VERSION = LEGACY_STACK
CACHE = ROOT / "cache" / "calibration"
WEB = dict(general=80, science=48, math=32, engineering=32)
COUNTS = dict(**WEB, multilingual=32, code=32, esc_can=4)
EDU = {k: v*2 for k, v in WEB.items()}
EXPANDED = dict(**EDU, kor_Hang=32, jpn_Jpan=16, cmn_Hani=16, code=64)
LAYOUTS = {RECIPE: COUNTS, LEGACY_STACK: dict(**EXPANDED, esc_can=8), PUBLIC: EXPANDED,
           ALIGNED: dict(general=96, science=56, math=52, engineering=46,
                         kor_Hang=102, jpn_Jpan=16, cmn_Hani=16, code=128),
           SENSITIVITY: {k: v*2 for k, v in EXPANDED.items()}}
LAYOUTS[FAST_MIX] = {k: 2*v for k, v in LAYOUTS[ALIGNED].items()}
LIMIT = 200_000_000
SEED = 314159
# The shard has education scores but no subject labels. Require distinct terms
# in the actual excerpt and keep unrelated pages out of the specialist pools.
_TOPICS = {
    "math": r"algebra|geometr\w*|trigonometr\w*|calculus|polynomial\w*|equations?|integers?|fractions?|probabilit\w*|theorems?|mathematic\w*|quadratic|triangle\w*|logarithm\w*|graphs?|derivatives?|integrals?|matrices|vectors?|axioms?|deduction|premises?|deductive|propositions?|logical|syllogism\w*|reasoning|statistic\w*|standard deviation|variance",
    "engineering": r"computers?|computing|software|algorithms?|programming|databases?|encryption|compilers?|networks?|processors?|engineer\w*|circuits?|semiconductors?|transistors?|electric\w*|electronics?|mechanical|robotics|sensors?|voltage|motors?|microcontrollers?|binary|protocols?|servers?|hardware|operating system|data structure\w*|bandwidth|microprocessors?",
    "science": r"biolog\w*|chemic\w*|chemistry|physic\w*|astronom\w*|genetic\w*|ecosystems?|molecules?|atoms?|species|planets?|organisms?|cells?|gravity|electrons?|scientific|bacteria|proteins?|dna|geolog\w*|climate|enzymes?|atmosphere|evolution|photosynthesis|galax\w*|quantum|experiments?",
    "general": r"histor\w*|civilization\w*|cultur\w*|soci\w*|econom\w*|government\w*|educat\w*|literature|language\w*|philosoph\w*|artist\w*|museum\w*|geograph\w*|tradition\w*|centur\w*|communities|community|agricultur\w*|learning|politic\w*|archaeolog\w*|music\w*|poetry|novels?|writ\w*|revolution\w*",
}
_TERMS = {k: re.compile(r"\b(?:" + v + r")\b") for k, v in _TOPICS.items()}


def topic(text):
    text = text.lower()
    scores = {k: len(set(pattern.findall(text))) for k, pattern in _TERMS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 3 else None


class _LimitedShard(_RemoteShard):
    transferred = 0
    limit = LIMIT

    def read(self, size=-1):
        if size < 0 or self.transferred + size > self.limit:
            raise OSError(f"{self.label} selection reached the {self.limit/1e6:.0f} MB read limit.")
        data = super().read(size)
        self.transferred += len(data)
        return data


class _SequentialShard(_LimitedShard):
    """Coalesce nearby parquet column reads, keeping at most one bounded range."""
    buffer = b""
    first = 0
    span = 8 << 20

    def needs_shard(self, pools, counts):
        # When the last underfilled topic on this shard is full, a rarer
        # topic may have already been scanned well into the next shard.
        for label, goal in counts.items():
            rows = pools[label]
            if len(rows) < goal:
                last = rows[-1][1] if rows else ()
                if len(last) < 7 or last[6] <= self.shard_index:
                    return True
        return False

    def read(self, size=-1):
        if size < 0:
            raise OSError("Expected a bounded parquet range")
        end = min(self.size, self.pos + size)
        if self.pos >= end:
            return b""
        if not (self.first <= self.pos and end <= self.first + len(self.buffer)):
            start = self.pos
            count = min(self.size-start, max(size, self.span))
            self.buffer = super().read(count)
            self.first = self.pos = start
        result = self.buffer[self.pos-self.first:end-self.first]
        self.pos = end
        return result


def _source_groups(source):
    import pyarrow.parquet as pq
    with pq.ParquetFile(source, pre_buffer=False) as table:
        # Deterministic, spread across the shard. Never fetch other columns.
        groups = list(range(table.num_row_groups))
        if not isinstance(source, _SequentialShard):
            random.Random(SEED).shuffle(groups)
        for i in groups[getattr(source, "start_group", 0):getattr(source, "stop_group", 64)]:
            chunk = table.read_row_group(i, columns=["text", "url", "score"], use_threads=False)
            yield i, chunk.to_pylist()


def _select(tokenizer, source, counts=WEB, *, pools=None, checkpoint=None, accept=None):
    if pools is None:
        pools = {label: [] for label in counts}
    seen, hosts, fragments = set(), Counter(), set()
    # Compact hashes bound RAM for the larger GSQ+ sample. Keep the original
    # tuple comparison for earlier recipes so their selections do not change.
    def pieces_of(tokens):
        if checkpoint:
            raw = np.asarray(tokens, dtype="<i4").tobytes()
            return {hashlib.sha256(raw[x:x+256]).digest() for x in range(0, len(raw), 256)}
        return {tuple(tokens[x:x+64]) for x in range(0, LENGTH, 64)}
    for pool in pools.values():
        for ids, record in pool:
            seen.add(record[3])
            hosts[record[4]] += 1
            fragments.update(pieces_of(ids))
    used = []
    groups = _source_groups(source)
    try:
        for ordinal, (group, rows) in enumerate(groups, getattr(source, "start_group", 0)):
            used.append(group)
            ranked = sorted(enumerate(rows), key=lambda pair: pair[1]["score"] or 0, reverse=True)
            for index, row in ranked:
                score = row["score"]
                if not score or score < 3.0:
                    break
                text = (row["text"] or "")[:12000].strip()
                if len(text) < 2600 or "<|turn>" in text or "<|channel>" in text:
                    continue
                try:
                    host = (urlsplit(row["url"] or "").hostname or "").removeprefix("www.")
                except ValueError:
                    continue
                if not host or hosts[host] >= 2:
                    continue
                hint = topic(text[:4400])
                if not hint or (not checkpoint and len(pools[hint]) >= counts[hint]):
                    continue
                tokens = tokenizer.encode(text, add_special_tokens=False).ids[:LENGTH]
                if len(tokens) != LENGTH or len(set(tokens)) < 165:
                    continue
                excerpt = tokenizer.decode(tokens, skip_special_tokens=False)
                label = topic(excerpt)
                if not label or len(pools[label]) >= counts[label]:
                    continue
                normalized = " ".join(excerpt.lower().split())
                digest = hashlib.sha256(normalized.encode()).hexdigest()
                pieces = pieces_of(tokens)
                if digest in seen or len(pieces) < 14 or len(pieces & fragments) >= 3:
                    continue
                record = [group, index, round(score, 4), digest]
                if checkpoint:
                    record.extend([host, ordinal])
                    if isinstance(source, _SequentialShard):
                        record.append(source.shard_index)
                    tokens = np.asarray(tokens, dtype="<i4")
                if accept is not None and not accept(label, tokens, record):
                    continue
                pools[label].append((tokens, record))
                seen.add(digest)
                hosts[host] += 1
                fragments.update(pieces)
                if checkpoint:
                    checkpoint(pools)
                    if (isinstance(source, _SequentialShard) and len(pools[label]) == counts[label]
                            and not source.needs_shard(pools, counts)):
                        return pools, used
                    if all(len(pools[k]) >= n for k, n in counts.items()):
                        return pools, used
            if not isinstance(source, _SequentialShard) or ordinal % 16 == 0:
                print(f"GSQ · FineWeb-Edu · {source.transferred/1e6:.1f} MB · " +
                      " · ".join(f"{k} {len(pools[k])}/{v}" for k, v in counts.items()), flush=True)
            if all(len(pools[k]) == n for k, n in counts.items()):
                return pools, used
    finally:
        groups.close()
    if isinstance(source, _SequentialShard):
        return pools, used
    raise ValueError("Insufficient distinct FineWeb-Edu excerpts for the requested topics.")


def download(tokenizer, counts=WEB):
    import httpx
    with httpx.Client(timeout=60, follow_redirects=True) as client, _LimitedShard(client) as source:
        pools, groups = _select(tokenizer, source, counts)
        return pools, dict(row_groups=groups, bytes_read=source.transferred)


def _digest(ids):
    return hashlib.sha256(ids.tobytes(order="C")).hexdigest()


def web_cache(folder, cache=CACHE, *, expanded=False, sensitivity=False):
    """Cache IDs and provenance, never executable code or the original web pages."""
    from safetensors import safe_open
    from safetensors.numpy import save_file
    from tokenizers import Tokenizer

    if cache.resolve() != cache:
        raise ValueError("Invalid calibration directory.")
    cache.mkdir(parents=True, exist_ok=True)
    path = folder / "tokenizer.json"
    with path.open("rb") as f:
        tokenizer_id = hashlib.file_digest(f, "sha256").hexdigest()
    counts = EDU if expanded else WEB
    if sensitivity:
        counts = {k: LAYOUTS[SENSITIVITY][k] for k in WEB}
    base = dict(recipe=SOURCE_VERSION if expanded else RECIPE, tokenizer=tokenizer_id, dataset=DATASET, revision=REVISION,
                shard=SHARD, license="ODC-By", topics="keyword heuristic", counts=counts)
    key = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
    target = _path(cache, f"fineweb-{key}.safetensors")
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    if not target.exists():
        print(f"GSQ · {DATASET} · {REVISION[:12]} · ODC-By · sampling", flush=True)
        with downloading("FineWeb-Edu"):
            pools, stats = download(tokenizer, counts)
        blocks = {k: np.array([r[0] for r in pools[k]], dtype="<i4") for k in counts}
        meta = dict(base, **stats, documents={k: [v[1] for v in pools[k]] for k in WEB},
                    digests={k: _digest(v) for k, v in blocks.items()})
        tmp = _path(cache, target.name + ".new")
        save_file(blocks, str(tmp), metadata={"info": json.dumps(meta, separators=(",", ":"))})
        with tmp.open("r+b") as f:
            os.fsync(f.fileno())
        tmp.replace(target)
    with safe_open(str(target), framework="numpy") as f:
        info = json.loads(f.metadata()["info"])
        if any(info[k] != v for k, v in base.items()) or set(f.keys()) != set(counts):
            raise ValueError("Wrong FineWeb-Edu token cache.")
        blocks = {k: f.get_tensor(k).copy() for k in WEB}
    vocab = tokenizer.get_vocab_size()
    for k, rows in blocks.items():
        if (rows.shape != (counts[k], LENGTH) or rows.dtype != np.dtype("<i4")
                or rows.min() < 0 or rows.max() >= vocab or _digest(rows) != info["digests"][k]):
            raise ValueError("Invalid FineWeb-Edu token cache: " + k)
    if len({r.tobytes() for group in blocks.values() for r in group}) != sum(counts.values()):
        raise ValueError("Duplicate FineWeb-Edu calibration windows.")
    print(f"GSQ · FineWeb-Edu · {sum(counts.values()) * LENGTH:,} cached tokens · {target.name}", flush=True)
    return tokenizer, blocks, info


def _telemetry(rng, index):
    """Independent log-reading examples to fill the four ESC/CAN windows."""
    if index % 2:
        values = rng.sample(range(23, 56), 8)
        return ("ESC 온도 기록에서 최소, 최대, 평균을 표기하는 Python 코드를 보여 줘.\n" + str(values),
                f"~~~python\nsamples = {values}\nprint(min(samples), max(samples), sum(samples) / len(samples))\n~~~\n"
                f"최저 {min(values)}°C, 최고 {max(values)}°C, 평균 {sum(values)/len(values)}°C입니다.")
    ms = sorted(rng.sample(range(0, 300), 8))
    return (f"기록된 CAN 수신 시각은 {ms}ms야. 인접한 시각 사이의 간격을 Python으로 계산해 줘.",
            f"~~~python\ntimes = {ms}\nprint([b - a for a, b in zip(times, times[1:])])\n~~~\n"
            f"간격은 {[b-a for a,b in zip(ms, ms[1:])]}ms입니다.")


def _local(tokenizer, label, count):
    """Only invoked when reproducing an older checkpoint's training set."""
    from quality_data31 import _READING, _esc_can_segment, _training, conversation

    rng = random.Random(f"{RECIPE}/{label}/{SEED}")
    readings = list(_READING)
    rng.shuffle(readings)
    for i in range(count):
        ids, pos, seg = [], [], []
        part = 0
        while len(ids) < LENGTH:
            if label == "esc_can" and i == 0 and part == 0:
                tokens, _ = _esc_can_segment(tokenizer)
            else:
                if label == "esc_can":
                    pair = _telemetry(rng, part+i)
                elif label == "multilingual" and part == 0 and readings:
                    pair = readings.pop()
                else:
                    kinds = (1, 6, 7, 10, 11) if label == "code" else (0, 2, 3, 4, 5, 8, 9)
                    pair = _training(rng, rng.choice(kinds))
                tokens, _ = conversation(tokenizer, *pair)
            n = min(len(tokens), LENGTH - len(ids))
            ids.extend(tokens[:n])
            pos.extend(range(n))
            seg.extend([part] * n)
            part += 1
        yield ids, pos, seg


def _shuffle(rows):
    random.Random(SEED).shuffle(rows)


def _chat_window(tokenizer, label, row, length=CHAT_LENGTH):
    """Pack independent continuation tasks, using only source text as answers."""
    instruction = {
        "kor_Hang": "다음 글의 뒷부분을 이어 써 줘.",
        "jpn_Jpan": "次の文章の続きを書いてください。",
        "cmn_Hani": "请续写下面的文章。",
        "code": "Continue the following source code.",
    }.get(label, "Continue the following passage.")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    start = encode("<bos><|turn>user\n" + instruction + "\n")
    middle = encode("<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
    end = encode("<turn|>\n")
    context = CHAT_PREFIX - len(start) - len(middle)
    answer = length - CHAT_PREFIX - len(end)
    if context < 4 or answer < 80:
        raise ValueError("Incompatible tokenizer for Gemma chat calibration.")
    ids = []
    for i in range(0, LENGTH, length):
        ids.extend(start)
        ids.extend(row[i:i+context])
        ids.extend(middle)
        ids.extend(row[i+context:i+context+answer])
        ids.extend(end)
    return ids, np.arange(LENGTH) % length, np.arange(LENGTH) // length


def chat_positions():
    # Logits at position p predict token p+1. Do not score the prompt or delimiters.
    within = np.linspace(CHAT_PREFIX - 1, CHAT_LENGTH - 10, CHAT_LENGTH // 16, dtype=int)
    return (np.arange(0, LENGTH, CHAT_LENGTH)[:, None] + within).ravel().tolist()


def fast_samples(segments):
    """Spread four samples over answer logits, with disjoint causal contexts where possible."""
    rng = random.Random(SEED)
    selected = {}
    for index, row in enumerate(segments):
        parts = int(row[-1]) + 1
        if parts == 1:
            continue
        length = LENGTH // parts
        if length not in (128, 256, 512):
            raise ValueError("Unsupported Fast chat segment length.")
        # Stratify by position in the answer, including short prefixes.
        available = length - 10 - (CHAT_PREFIX - 1) + 1
        spans = list(range(parts)) * max(1, 4 // parts)
        rng.shuffle(spans)
        selected[index] = sorted(
            part * length + CHAT_PREFIX - 1 + rng.randrange(j*available//4, (j+1)*available//4)
            for j, part in enumerate(spans[:4]))
    return selected


def build(folder, mode, cache=CACHE, *, recipe=PUBLIC):
    """Balance takes the first half of each subject and programming language."""
    if recipe == LARGE and mode in JOINT_WINDOWS:
        from .quant_plus_mix import joint_mix
        from .quantization import tokenizer_hash
        data, info = joint_mix(folder, cache, tokenizer_hash(folder), JOINT_WINDOWS[mode],
                               f"GSQ · {mode}")
        info.update(recipe=LARGE, mode=mode)
        return data, info
    if mode not in ("balanced", "high") or recipe not in LAYOUTS:
        raise ValueError("Invalid calibration mix mode.")
    expanded = recipe != RECIPE
    wide = recipe in (SENSITIVITY, FAST_MIX)
    if wide and mode != "high":
        raise ValueError("Sensitivity always uses all 1,024 windows.")
    tokenizer, web, info = web_cache(folder, cache, expanded=expanded,
                                     **({"sensitivity":True} if wide else {}))
    layout = LAYOUTS[recipe]
    counts = {k: v // (2 if mode == "balanced" else 1) for k, v in layout.items()}
    if expanded:
        from .quant_sources import public_windows
        options = {}
        if wide:
            options["sensitivity"] = True
        if recipe in (ALIGNED, FAST_MIX):
            options["aligned"] = True
        public, sources = public_windows(tokenizer, info["tokenizer"], cache, mode == "balanced", **options)
        if set(public) != EXPANDED.keys() - WEB.keys():
            raise ValueError("Incomplete FineWeb2 / Stack-Edu calibration.")
        web = {**web, **public}
    examples = []
    for label, count in counts.items():
        if label in web:
            if len(web[label]) < count:
                raise ValueError("Too few calibration windows for " + label)
            for row in web[label][:count]:
                if recipe in (ALIGNED, FAST_MIX) and len(examples) % 2:
                    length = (128, 256, 512)[(len(examples)//2) % 3] if recipe == FAST_MIX else CHAT_LENGTH
                    examples.append(_chat_window(tokenizer, label, row, length))
                else:
                    examples.append((row, range(LENGTH), [0]*LENGTH))
        elif recipe in (RECIPE, LEGACY_STACK):
            examples.extend(_local(tokenizer, label, count))
        else:
            raise ValueError("Missing public calibration source: " + label)
    _shuffle(examples)
    ids, pos, seg = [np.asarray(field, dtype="<i4") for field in zip(*examples)]
    if len({row.tobytes() for row in ids}) != len(ids):
        raise ValueError("Duplicate calibration windows.")
    digest = hashlib.sha256()
    for a in (ids, pos, seg):
        digest.update(memoryview(a).cast("B"))
    metadata = dict(recipe=recipe, mode=mode, tokenizer=info["tokenizer"], seed=SEED,
                    sha256=digest.hexdigest(), dataset=DATASET, revision=REVISION, shard=SHARD,
                    license=info["license"], topics=info["topics"], tokens_per_window=LENGTH,
                    windows=counts, tokens=ids.size, web_tokens=sum(counts[k] for k in WEB)*LENGTH,
                    web_sha256={k: _digest(a[:counts[k]]) for k, a in web.items()})
    if expanded:
        # Keep the database license scoped to English data. Source-code
        # licenses are per file and must not inherit the web dataset's tag.
        sources["fineweb_edu"] = {key: metadata.pop(key) for key in ("dataset","revision","shard","license","topics")}
        sources["fineweb_edu"].update(counts={k:counts[k] for k in WEB},
                                      terms="https://commoncrawl.org/terms-of-use")
        metadata.update(sources=sources, fineweb2_tokens=sum(counts[k] for k in public if k != "code")*LENGTH,
                        stack_tokens=counts["code"]*LENGTH, local_tokens=counts.get("esc_can",0)*LENGTH)
    if recipe == FAST_MIX:
        lengths = Counter(int(LENGTH // (int(v) + 1)) for v in seg[:, -1])
        metadata.update(context_windows={str(k): v for k, v in sorted(lengths.items())},
                        chat_prefix=CHAT_PREFIX, chat_task="source continuation",
                        chat_windows=int(np.count_nonzero(seg[:, -1])))
    if recipe == ALIGNED:
        metadata.update(chat_windows=np.flatnonzero(seg[:, -1]).tolist(),
                        chat_length=CHAT_LENGTH, chat_prefix=CHAT_PREFIX,
                        chat_positions=chat_positions(), chat_task="source continuation")
    return (ids, pos, seg), metadata


def kl_schedule(info, steps):
    """Recover train labels in build order without changing the v1 cache."""
    from . import quant_refine_mix
    if info["recipe"] in quant_refine_mix.RECIPES:
        return quant_refine_mix.schedule(info, steps)
    if info["recipe"] == LARGE:
        return _large_kl_schedule(info, steps)
    layout = LAYOUTS.get(info["recipe"])
    if (layout is None or info["mode"] != "high" or info["seed"] != SEED
            or info["windows"] != layout or info["tokens_per_window"] != LENGTH
            or info["tokens"] != sum(layout.values()) * LENGTH):
        raise ValueError("Invalid full KL calibration mix.")
    labels = [k for k, count in layout.items() for _ in range(count)]
    _shuffle(labels)
    batches = [[] for _ in range(steps)]
    comparison = []
    if info["recipe"] == ALIGNED:
        chats = set(info["chat_windows"])
        if (len(chats) != len(labels)//2 or steps != 32 or info["chat_positions"] != chat_positions()
                or not chats <= set(range(len(labels)))):
            raise ValueError("Invalid chat calibration schedule.")
        # Spread each source across steps. Every step gets 8 plain and 8 chat rows.
        for chat in (False, True):
            offset = 0
            for label in layout:
                indices = [i for i, k in enumerate(labels) if k == label and (i in chats) == chat]
                comparison.append(indices[0])
                for j, idx in enumerate(indices):
                    batches[(offset + j) % steps].append(idx)
                offset += len(indices)
        return dict(version=4, sha256=info["sha256"], batches=batches, comparison=comparison,
                    position_stride=16, chat_positions=info["chat_positions"])
    # Alternate Japanese and Chinese. Preserve v1/v2 offsets on resume.
    offset = 0
    for label, count in layout.items():
        indices = [i for i, k in enumerate(labels) if k == label]
        comparison.append(indices[0])
        full = count // steps * steps
        for j, idx in enumerate(indices[:full]):
            batches[j % steps].append(idx)
        extra = indices[full:]
        for j, idx in enumerate(extra):
            batches[(offset + j * steps // len(extra)) % steps].append(idx)
        if extra:
            offset += 1
    if sorted(i for batch in batches for i in batch) != list(range(len(labels))) or not all(batches):
        raise ValueError("Incomplete KL window schedule.")
    return dict(version={RECIPE:1, LEGACY_STACK:2, PUBLIC:3}[info["recipe"]],
                sha256=info["sha256"], batches=batches, comparison=comparison,
                position_stride=16)


def _large_kl_schedule(info, steps):
    from .quant_plus_mix import _chat_rows, schedule
    from .quant_sources import CODE

    order = schedule(JOINT_WINDOWS["high"])
    labels = ["code" if k in CODE else k for k in order]
    if (steps != 32 or info["mode"] != "high" or info["seed"] != SEED
            or info["tokens_per_window"] != LENGTH or info["tokens"] != len(order)*LENGTH
            or info["windows"] != Counter(labels) or info["languages"] != Counter(order)
            or info["chat_windows"] != _chat_rows(order) or info["chat_positions"] != chat_positions()
            or info["chat_length"] != CHAT_LENGTH or info["chat_prefix"] != CHAT_PREFIX):
        raise ValueError("Invalid expanded KL calibration mix.")
    chats = set(info["chat_windows"])
    batches = [[] for _ in range(steps)]
    comparison = []
    offset = 0
    for chat in (False, True):
        for topic in dict.fromkeys(labels):
            ix = [i for i, k in enumerate(labels) if k == topic and (i in chats) == chat]
            comparison.append(ix[0])
            for i in ix:
                batches[offset % steps].append(i)
                offset += 1
    if any(len(b) != 125 or len(chats.intersection(b)) not in (62, 63) for b in batches):
        raise ValueError("Incomplete KL coverage")
    return dict(version=7, sha256=info["sha256"], batches=batches, comparison=comparison,
                position_stride=16, chat_positions=info["chat_positions"],
                rolling=True, cache_windows=16)


def enable_for_new_job(job, mode, percent):
    # Register both stages before bind. A resumed joint-only mix must
    # retain the original KL protocol even if KL hasn't started yet.
    if "identity" in job.state:
        return
    if mode in ("balanced", "high"):
        from .quant_search import MODES
        from .quant_high import RECIPE as mixed_recipe
        from .quant_post import policy
        job.state["post_recipe"] = policy(mode, percent is not None)
        job.state["block_recipe"] = mixed_recipe
        job.state["search_seconds"] = MODES[mode]["seconds"]
    if mode in ("balanced", "high") and percent is None:
        job.state["joint_recipe"] = LARGE
    if mode == "high":
        job.state["kl_recipe"] = LARGE
        if percent is not None:
            job.state["gsq_plus_recipe"] = UNIQUE_RECIPE
        # High+ shares the High KL recipe. Preserve the stage list on resume.
        job.state["scale_kl_recipe"] = "ggml-scale-v1"


def prepare(job, folder, mode):
    from . import quant_refine_mix
    stages = [s for s in ("joint", "kl") if s + "_recipe" in job.state]
    recipes = {job.state[s + "_recipe"] for s in stages}
    refining = stages == ["kl"] and job.state["kl_recipe"] in quant_refine_mix.RECIPES
    if not refining and (len(recipes) != 1 or not recipes <= (LAYOUTS.keys() | {LARGE})):
        raise ValueError("Unsupported calibration recipe.")
    if "kl" in stages and mode != "high":
        raise ValueError("Full KL calibration requires High Quality.")
    if refining:
        prepared = quant_refine_mix.build(
            folder, ROOT/"cache"/"gsq-plus", job.state["identity"]["tokenizer"],
            steps=job.state["refine_steps"], recipe=job.state["kl_recipe"])
        if job.state["kl_recipe"] == quant_refine_mix.RECIPE:
            data, info, job.refine_guard = prepared
        else:
            data, info = prepared
    elif recipes == {LARGE}:
        data, info = build(folder, mode, cache=ROOT/"cache"/"gsq-plus", recipe=LARGE)
        if info.get("tokenizer") != job.state["identity"]["tokenizer"]:
            raise ValueError("Tokenizer changed since starting calibration.")
    else:
        data, info = build(folder, mode, recipe=recipes.pop())
    records = {s + "_calibration": info for s in stages}
    if any(job.state.get(k, info) != info for k in records):
        raise ValueError("Calibration data differs from the checkpoint.")
    if not records.keys() <= job.state.keys():
        job.save(**records)
    for stage in stages:
        setattr(job, stage + "_data", data)
    if "stack_tokens" in info:
        rest = f"{info['fineweb2_tokens']:,} FineWeb2 + {info['stack_tokens']:,} Stack-Edu"
        if info["local_tokens"]:
            rest += f" + {info['local_tokens']:,} legacy"
    else:
        rest = f"{info['tokens']-info['web_tokens']:,} local"
    title = f"Refine · {job.state['refine_steps']} steps" if refining else f"GSQ · {mode}"
    print(f"{title} · {info['web_tokens']:,} FineWeb-Edu + {rest} · "
          f"{info['tokens']:,} tokens · {info['sha256'][:12]}", flush=True)
    if info.get("recipe") in (ALIGNED, LARGE):
        print(f"GSQ · {info['recipe']} · 한국어 {info['windows']['kor_Hang']} · 코드 {info['windows']['code']} · "
              f"대화 형식 {len(info['chat_windows'])}/{len(data[0])}구간", flush=True)
