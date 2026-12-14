import argparse
import csv
import hashlib
import json
import re
import struct
from collections import Counter
from pathlib import Path

CHUNK = 8 * 1024 * 1024

def scan(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f'Folder not found: {folder}')
    index = folder / 'model.safetensors.index.json'
    expected = None
    if index.is_file():
        expected = json.loads(index.read_text(encoding='utf-8'))['weight_map']
        paths = sorted({folder / name for name in expected.values()})
    else:
        paths = sorted(folder.glob('*.safetensors'))
    if not paths:
        raise ValueError(f'No safetensors files: {folder}')
    out = {}
    for path in paths:
        print(f'  Reading {path.name}', flush=True)
        with path.open('rb') as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise ValueError(f'Invalid header: {path}')
            length = struct.unpack('<Q', raw)[0]
            if length > 100_000_000 or length + 8 > path.stat().st_size:
                raise ValueError(f'Invalid header size: {path}')
            header = json.loads(f.read(length))
            start = 8 + length
            entries = sorted(((k, v) for k, v in header.items() if k != '__metadata__'), key=lambda x: x[1]['data_offsets'][0])
            for key, info in entries:
                if key in out:
                    raise ValueError(f'Duplicate tensor: {key}')
                a, b = info['data_offsets']
                if not 0 <= a <= b <= path.stat().st_size - start:
                    raise ValueError(f'Invalid tensor offsets: {key}')
                f.seek(start + a)
                h = hashlib.sha256()
                remaining = b - a
                while remaining:
                    data = f.read(min(CHUNK, remaining))
                    if not data:
                        raise ValueError(f'Truncated tensor: {key}')
                    h.update(data)
                    remaining -= len(data)
                out[key] = (info['dtype'], tuple(info['shape']), h.hexdigest())
    if expected is not None and set(expected) != set(out):
        raise ValueError(f'Index and tensor names differ: {folder}')
    return out

def status(a, b):
    if a is None or b is None:
        return 'MISSING'
    if a[:2] != b[:2]:
        return 'SHAPE_OR_DTYPE_MISMATCH'
    return 'EXACT' if a[2] == b[2] else 'DIFFERENT'

def group(key):
    m = re.search(r'(?:^|\.)layers\.(\d+)\.', key)
    layer = m.group(1) if m else ''
    parts = key.lower().split('.')
    if any(x in parts for x in ('self_attn', 'attention', 'attn')):
        kind = 'attention'
    elif any(x in parts for x in ('mlp', 'experts', 'shared_expert', 'shared_mlp', 'router', 'moe')):
        kind = 'mlp_or_moe'
    else:
        kind = 'other'
    return layer, kind

def main():
    p = argparse.ArgumentParser(description='Read-only, streaming exact comparison of three Safetensors checkpoints.')
    p.add_argument('base'); p.add_argument('reference'); p.add_argument('mine')
    p.add_argument('--output', default='model_weight_comparison.csv')
    a = p.parse_args()
    data = []
    for label, path in [('BASE', a.base), ('REFERENCE', a.reference), ('MINE', a.mine)]:
        print(f'{label}: {path}', flush=True)
        data.append(scan(path))
    base, ref, mine = data
    keys = sorted(set(base) | set(ref) | set(mine))
    counts = [Counter(), Counter(), Counter()]
    changed = [Counter(), Counter()]
    with open(a.output, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['tensor', 'layer', 'group', 'base_vs_reference', 'base_vs_mine', 'reference_vs_mine'])
        for k in keys:
            b, r, m = base.get(k), ref.get(k), mine.get(k)
            statuses = [status(b,r), status(b,m), status(r,m)]
            layer, kind = group(k)
            w.writerow([k, layer, kind, *statuses])
            for c,s in zip(counts,statuses): c[s] += 1
            for c,s in zip(changed,statuses[:2]):
                if s == 'DIFFERENT': c[(layer, kind)] += 1
    for label, c in zip(['BASE vs REFERENCE','BASE vs MINE','REFERENCE vs MINE'], counts):
        print(f'{label}: {dict(c)}')
    for label,c in zip(['REFERENCE','MINE'],changed):
        print(f'Changed tensors by layer/group ({label}):')
        for (layer,kind),n in sorted(c.items(),key=lambda x:(int(x[0][0]) if x[0][0] else -1,x[0][1])):
            print(f'  layer={layer or "n/a"} {kind}: {n}')
    print(f'All tensor payloads exact (reference vs mine): {counts[2]["EXACT"] == len(keys)}')
    print(f'CSV: {Path(a.output).resolve()}')

if __name__ == '__main__':
    main()
