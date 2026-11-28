#!/usr/bin/env python3
"""Compare effective Hydra configs (resolved .hydra/config.yaml) of production attempts with an official-tree attempt."""
import sys, yaml, json
from pathlib import Path
def flat(d, p=''):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f'{p}.{k}' if p else k))
    else:
        out[p] = d
    return out
off = flat(yaml.safe_load(open(sys.argv[1])))
for prod in sys.argv[2:]:
    pr = flat(yaml.safe_load(open(prod)))
    diffs = {k: (off.get(k), pr.get(k)) for k in sorted(set(off) | set(pr)) if off.get(k) != pr.get(k)}
    # path-like differences are expected; show them compactly
    print('==', prod)
    for k, (a, b) in diffs.items():
        print(f'   {k}: official={str(a)[:110]!s} | production={str(b)[:110]!s}')
