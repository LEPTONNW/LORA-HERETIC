# SPDX-License-Identifier: AGPL-3.0-or-later
"""Public calibration windows for refinement, including legacy repeated schedules."""
from __future__ import annotations

import ast
import hashlib
import random
import re
import textwrap
from collections import Counter

MODES = {"refine": 8, "refine16": 16, "refine24": 24, "refine32": 32}
REPEATED = "refine-stack-4m-v1"
UNIQUE = "refine-stack-unique-v2"
LION_PAIRS = "refine-stack-unique-v3"
ACCUMULATED = "refine-stack-unique-v4"
RECIPE = "refine-prompt-mix-v5"
RECIPES = (REPEATED, UNIQUE, LION_PAIRS, ACCUMULATED, RECIPE)
WINDOWS, LENGTH, STRIDE = 4000, 1024, 16
PER_STEP = WINDOWS // 8
ROWS = LENGTH // STRIDE


def window_count(steps, recipe):
    if steps not in MODES.values() or recipe not in RECIPES:
        raise ValueError("Invalid refinement length or recipe")
    if recipe == RECIPE:
        from .quant_refine_data import UNITS
        return steps*UNITS
    return WINDOWS if recipe == REPEATED else steps*PER_STEP


def _functions(text):
    # A Stack-Edu window can start/end inside a module. Parse isolated, bounded
    # functions only. Source is never executed or imported.
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not re.match(r"^\s*(?:async )?def \w+\(.*\).*:\s*$", line):
            continue
        indent = len(line) - len(line.lstrip())
        end = i + 1
        while end < len(lines) and (not lines[end].strip() or
                                     len(lines[end]) - len(lines[end].lstrip()) > indent):
            end += 1
        if end == len(lines) or end <= i+1:
            continue
        source = textwrap.dedent("\n".join(lines[i:end])).rstrip()
        try:
            fn = ast.parse(source).body[0]
        except (SyntaxError, ValueError, RecursionError):
            continue
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield source, fn


def _tasks(text, label, preferred):
    if label == "Python":
        functions = list(_functions(text))
        for kind in dict.fromkeys((preferred, "explanation", "implementation", "debug")):
            for source, fn in functions:
                doc = ast.get_docstring(fn)
                header, body = source.split("\n", 1)
                if kind == "explanation" and doc and len(doc) >= 32 and len(fn.body) > 1:
                    lines = source.splitlines()
                    prompt = "\n".join([header, *lines[fn.body[0].end_lineno:]])
                    yield kind, "Explain this Python function.\n" + prompt, doc
                elif kind == "implementation" and doc and len(fn.body) > 1:
                    yield kind, "Implement this Python function.\n" + header + "\n" + doc, source
                elif kind == "debug":
                    yield kind, "Fix the missing colon and return the Python function.\n" + header[:-1] + "\n" + body, source
    # One controlled, reversible missing-line task for non-Python sources or
    # truncated functions. Never derive supervision from a benchmark answer.
    lines = text.splitlines()
    for i in range(3, len(lines)-3):
        if len(lines[i].strip()) >= 20 and not lines[i].lstrip().startswith(("#", "//", "*", "/*")):
            snippet = lines[i-3:i+4]
            prompt = "\n".join([*snippet[:3], "<missing line>", *snippet[4:]])
            yield "repair", f"Restore the missing line of {label} and return the full snippet.\n" + prompt, "\n".join(snippet)
            break


def _task_window(tok, row, label, preferred):
    import numpy as np

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    text = tok.decode(row.tolist(), skip_special_tokens=False)
    for kind, prompt, target in _tasks(text, label, preferred):
        start = encode("<bos><|turn>user\n" + prompt + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
        answer = encode(target)
        prefix = start + answer + encode("<turn|>\n")
        n = len(prefix)
        if n > LENGTH-128 or len(answer) < 8:
            continue
        # No padding. Isolate the unused source tail with a fresh causal segment.
        # Score the actual answer, then any remaining positions on the raw tail.
        take = min(ROWS, len(answer))
        used = np.linspace(len(start)-1, len(start)+len(answer)-2, take, dtype=int)
        rest = np.linspace(n, LENGTH-2, ROWS-take, dtype=int)
        positions = np.r_[np.arange(n), np.arange(LENGTH-n)]
        return (kind, np.r_[prefix, row[n:]], positions, np.arange(LENGTH) >= n, np.r_[used, rest])
    return None


def build(folder, cache, tokenizer_id, *, steps=8, recipe=RECIPE):
    if recipe == RECIPE:
        from .quant_refine_data import build as prompts
        return prompts(folder, cache, tokenizer_id, steps)
    import numpy as np
    from . import quant_calibration as cal
    from .quant_plus_mix import collect_mix
    from .quant_sources import CODE

    if cache.resolve() != cache:
        raise ValueError("Invalid refinement data directory")
    cache.mkdir(parents=True, exist_ok=True)
    windows = window_count(steps, recipe)
    ids, tok, order, _, sources, topics, counts = collect_mix(
        folder, cache, tokenizer_id, windows, "Refine · calibration", unique_refine=recipe != REPEATED)
    if ids.shape != (windows, LENGTH) or len(order) != windows:
        raise ValueError("Incomplete refinement calibration")
    raw_digest = hashlib.sha256(memoryview(ids).cast("B")).hexdigest()
    pos = np.tile(np.arange(LENGTH, dtype="<i4"), (windows, 1))
    seg = np.zeros_like(pos)
    scored = np.tile(np.arange(STRIDE-1, LENGTH, STRIDE, dtype="<i4"), (windows, 1))
    seen, tasks = Counter(), Counter()
    for i, label in enumerate(order):
        ordinal = seen[label]
        seen[label] += 1
        if label in CODE and (label == "Python" and ordinal % 4 != 0 or ordinal % 4 == 3):
            preferred = ("implementation", "explanation", "debug")[(ordinal % 4)-1]
            task = _task_window(tok, ids[i], label, preferred)
            if task is not None:
                kind, ids[i], pos[i], seg[i], scored[i] = task
                tasks[kind] += 1
                continue
        if ordinal % 2:
            topic = "code" if label in CODE else label
            ids[i], pos[i], seg[i] = cal._chat_window(tok, topic, ids[i])
            scored[i] = cal.chat_positions()
            tasks["continuation"] += 1
        else:
            tasks["raw"] += 1
    if (np.any(np.diff(scored, axis=1) <= 0) or scored.min() < 0 or scored.max() >= LENGTH
            or len({hashlib.sha256(row).digest() for row in ids}) != windows):
        raise ValueError("Invalid refinement windows or KL positions")
    data = ids, pos, seg, scored
    digest = hashlib.sha256()
    for a in data:
        digest.update(memoryview(a).cast("B"))
    info = dict(recipe=recipe, tokenizer=tokenizer_id, sha256=digest.hexdigest(), sources=sources,
                tokens_per_window=LENGTH, tokens=ids.size, windows=dict(topics), languages=dict(counts),
                tasks=dict(tasks), web_tokens=sum(counts[k] for k in cal.WEB)*LENGTH,
                stack_tokens=topics["code"]*LENGTH, local_tokens=0,
                fineweb2_tokens=sum(counts[k] for k in ("kor_Hang", "jpn_Jpan", "cmn_Hani"))*LENGTH)
    if recipe != REPEATED:
        info.update(source_sha256=raw_digest, distinct_windows=windows)
    print(f"Refine · calibration · {ids.size:,} tokens · {dict(tasks)}", flush=True)
    return data, info


def schedule(info, steps):
    if info["recipe"] == RECIPE:
        from .quant_refine_data import schedule as prompts
        return prompts(info, steps)
    from .quant_plus_mix import schedule as mix_order
    from .quant_sources import CODE

    windows = window_count(steps, info["recipe"])
    epochs = steps//8 if info["recipe"] == REPEATED else 1
    order = mix_order(windows)
    domains = ["code" if label in CODE else label for label in order]
    if (info["tokens"] != windows * LENGTH
            or info["tokens_per_window"] != LENGTH or info["languages"] != dict(Counter(order))
            or info["windows"] != dict(Counter(domains))):
        raise ValueError("Invalid refinement schedule")
    # Shuffle within each language across the full pool. Only legacy jobs
    # repeat the same 4,000 rows with a different seed for each round.
    batches = []
    for epoch in range(epochs):
        permutation = list(range(windows))
        rng = random.Random(314159 + epoch)
        for name in dict.fromkeys(order):
            group = [i for i, label in enumerate(order) if label == name]
            shuffled = group.copy()
            rng.shuffle(shuffled)
            for i, idx in zip(group, shuffled, strict=True):
                permutation[i] = idx
        batches.extend(permutation[i:i+PER_STEP] for i in range(0, windows, PER_STEP))
    if len(batches) != steps or Counter(i for batch in batches for i in batch) != dict.fromkeys(range(windows), epochs):
        raise ValueError("Incomplete refinement window coverage")
    if info["recipe"] in (LION_PAIRS, ACCUMULATED):
        # Keep the full IQ sweep in both modes. A v3 resume must reproduce
        # the original schedule byte for byte for the teacher cache signature.
        paired = info["recipe"] == LION_PAIRS
        return dict(version=7 if paired else 8, sha256=info["sha256"], batches=batches, domains=domains,
                    iq_batches=batches, position_stride=STRIDE, rolling=True, epochs=epochs,
                    cache_windows=125, updates_per_step=8 if paired else 1)
    iq = []
    for step, batch in enumerate(batches):
        groups = {name: [i for i in batch if order[i] == name] for name in dict.fromkeys(order)}
        if not all(groups.values()) or len(groups["Python"]) < 2:
            raise ValueError("Missing programming language or topic in refinement batch")
        sample = [indices[step % len(indices)] for indices in groups.values()]
        python = groups["Python"]
        sample.append(python[(step+1) % len(python)])
        if len(set(sample)) != 16:
            raise ValueError("Incomplete IQ adjustment sample")
        iq.append(sample)
    return dict(version=6 if info["recipe"] == UNIQUE else 5, sha256=info["sha256"],
                batches=batches, domains=domains, iq_batches=iq, position_stride=STRIDE,
                rolling=True, epochs=epochs, cache_windows=125)
