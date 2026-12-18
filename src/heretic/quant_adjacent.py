# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two legal choices per decoder matrix, with alternating adjacent precisions."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from collections import defaultdict

import numpy as np

from .quant_block import Packed
from .quant_budget import ORDER, WIDE_ORDER, wide_grid

# Ascending stored bytes, matching the mixed-profile allocator. Do not
# change the allocator signature or invalidate an existing sensitivity run.
GRIDS = {
    "IQ2_S": ORDER, "IQ2_M": ORDER, "IQ3_S": ORDER,
    "IQ2_XS": ("IQ2_XS", *ORDER),
    "IQ3_XS": ("IQ3_XXS", *ORDER[1:]),
    "Q4_K_M": ("Q4_K", "Q6_K"),
}
ROTATE = 8


def neighborhoods(rows, current, excluded, profile, *, labels=None):
    """Every eligible projection participates. Balance up/down within a size class."""
    from . import quant_gemma as gemma
    grid = WIDE_ORDER if wide_grid(profile, rows) else GRIDS[profile]
    if grid is WIDE_ORDER and current.get(gemma.HEAD) in gemma.HEADS:
        # A winning depth layout may use formats below the ordinary profile grid.
        ordinary = gemma.grid(profile)
        if all(current[r["name"]] in ordinary for r in rows if r["layer"] < 60):
            grid = ordinary
    groups = defaultdict(list)
    for row in rows:
        key = row["name"]
        if row["layer"] < 60 and key not in excluded:
            i = grid.index(current[key])
            # First offer upgrades to matrices most damaged by the lower format.
            lo, hi = grid[max(0, i-1)], grid[min(len(grid)-1, i+1)]
            impact = row["influence"] * (row["types"][lo]["validation"] -
                                         row["types"][hi]["validation"])
            groups[labels[key] if labels else "", row["n"], i].append((-impact, key))
    if not groups:
        return []
    first, second = {}, {}
    for (_, _, i), group in sorted(groups.items()):
        for j, (_, key) in enumerate(sorted(group)):
            if i == 0 or i == len(grid)-1:
                first[key] = second[key] = grid[1 if i == 0 else -2]
            else:
                direction = 1 if j < (len(group)+1)//2 else -1
                first[key], second[key] = grid[i+direction], grid[i-direction]
    names = [r["name"] for r in rows if r["name"] in first]
    return [{k: opt[k] for k in names} for opt in ([first] if first == second else [first, second])]


def movable(sizes):
    """Is any nonempty set of upgrades exactly paid for by downgrades?"""
    diffs = [int(b)-int(a) for a, b in sizes]
    unit = math.gcd(*diffs)
    if not unit or min(diffs) >= 0 or max(diffs) <= 0:
        return False
    up = down = 1
    for delta in diffs:
        if delta > 0:
            up |= up << (delta//unit)
        elif delta < 0:
            down |= down << (-delta//unit)
        if (up & down) > 1:
            return True
    return False


def spec(key, fmt):
    import dense31 as d

    kind = d.gguf.GGMLQuantizationType[fmt]
    width, size = d.gguf.GGML_QUANT_SIZES[kind]
    shape = tuple(d.hdr[key]["shape"])
    if len(shape) != 2 or shape[1] % width:
        raise ValueError(f"Invalid alternative matrix shape: {key}")
    return kind, shape, width, size, math.prod(shape)//width*size


def fingerprint(plans, current, *, labels=None):
    # The key order also identifies the coordinate order of every saved Adam state.
    payload = [list(current.items()), [list(p.items()) for p in plans], ROTATE]
    if labels:
        payload.append(sorted(labels.items()))
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


class OptionCache:
    """Append each distinct packed neighbor at most once. Never cache FP32 layers.

    The Windows file cache holds the active bytes in RAM and can page out cold
    data. Close views before extending the file on a change of neighborhood.
    """
    def __init__(self, job, encode):
        self.job, self.encode = job, encode
        self.entries = dict(job.state.get("adjacent_cache", {})) if job else {}
        self.verified = set()

    def load(self, plan):
        if not self.job:
            return {k: self.encode(k, fmt) for k, fmt in plan.items()}
        path = self.job.path("options.bin")
        layout = {k: spec(k, fmt) for k, fmt in plan.items()}
        info = self.entries
        end = sum(entry[1] for entry in info.values())
        pending = sum(layout[k][-1] for k, fmt in plan.items() if k+"|"+fmt not in info)
        print(f"RCO · KL cache · {len(plan)} matrices · {pending/2**30:.2f} GiB new · "
              f"{(end+pending)/2**30:.2f} GiB total", flush=True)
        with path.open("r+b" if info else "w+b") as f:
            if os.fstat(f.fileno()).st_size < end:
                raise ValueError("Truncated KL option cache")
            extra = max(0, end+pending-os.fstat(f.fileno()).st_size)
            if extra > shutil.disk_usage(path.parent).free:
                raise OSError(f"KL 후보 캐시를 위해 디스크에 {extra/2**30:.2f} GiB가 필요합니다.")
            for i, (key, fmt) in enumerate(plan.items(), 1):
                name = key+"|"+fmt
                size = layout[key][-1]
                if name in info:
                    offset, length, digest = info[name]
                    if length != size or offset < 0 or offset+size > end:
                        raise ValueError(f"Invalid KL option layout: {name}")
                    if name not in self.verified:
                        f.seek(offset)
                        if hashlib.sha256(f.read(size)).hexdigest() != digest:
                            raise ValueError(f"Invalid KL option checksum: {name}")
                else:
                    p = self.encode(key, fmt)
                    raw = memoryview(p.data).cast("B")
                    if p.kind.name != fmt or len(raw) != size or tuple(p.shape) != layout[key][1]:
                        raise ValueError(f"Unexpected KL option: {name}")
                    f.seek(end)
                    if f.write(raw) != size:
                        raise OSError("Incomplete KL candidate write")
                    f.flush()
                    os.fsync(f.fileno())
                    info[name] = [end, size, hashlib.sha256(raw).hexdigest()]
                    end += size
                    del raw, p
                    self.job.save(f"KL options {i}/{len(plan)}", adjacent_cache=info)
                self.verified.add(name)
                if i % 10 == 0 or i == len(plan):
                    print(f"RCO · KL options · {i}/{len(plan)}", flush=True)

        data = np.memmap(path, dtype=np.uint8, mode="r", shape=(end,))
        result = {}
        for key, fmt in plan.items():
            kind, shape, width, size, n = layout[key]
            start = info[key+"|"+fmt][0]
            buf = data[start:start+n].reshape(shape[0], shape[1]//width, size)
            result[key] = Packed(buf, kind, shape, width)
        return result
