#!/usr/bin/env python3
"""Independent DER for dscore-style runs: reference RTTM (file or dir), hypothesis RTTMs (dir or list),
collar 0, overlap scored, no UEM (each file scored over the extent of reference and hypothesis).
Optional --replace URI=path to substitute one hypothesis file (dither draws).
Usage: own_der_dir.py --ref REF --hyp DIR [--replace URI=FILE] [--uris FILE_LIST] [--per-file]
"""
import argparse, glob, json, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from own_der import file_components


def load(paths):
    d = defaultdict(list)
    for p in paths:
        for line in open(p):
            x = line.split()
            if not x or x[0] != 'SPEAKER':
                continue
            s = float(x[3]); e = s + float(x[4])
            d[x[1]].append((x[7], s, e))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True); ap.add_argument('--hyp', required=True)
    ap.add_argument('--replace', action='append', default=[])
    ap.add_argument('--per-file', action='store_true')
    ap.add_argument('--hyp-glob', default='*.rttm')
    a = ap.parse_args()
    refp = sorted(glob.glob(os.path.join(a.ref, '*.rttm'))) if os.path.isdir(a.ref) else [a.ref]
    ref = load(refp)
    hypp = sorted(glob.glob(os.path.join(a.hyp, a.hyp_glob)))
    hyp = load(hypp)
    for r in a.replace:
        u, p = r.split('=', 1)
        hyp[u] = load([p]).get(u, [])
    uris = sorted(set(ref) | set(hyp))
    tot = dict(total=0.0, miss=0.0, fa=0.0, conf=0.0)
    per = {}
    for u in uris:
        segs = ref.get(u, []) + hyp.get(u, [])
        if not segs:
            continue
        lo = min(s for _, s, _ in segs); hi = max(e for _, _, e in segs)
        c = file_components(ref.get(u, []), hyp.get(u, []), [(lo, hi)])
        per[u] = c
        for k in tot:
            tot[k] += c[k]
    der = 100 * (tot['miss'] + tot['fa'] + tot['conf']) / tot['total']
    out = dict(ref=a.ref, hyp=a.hyp, replace=a.replace, files=len(per), ref_only=sorted(set(ref) - set(hyp)),
               hyp_only=sorted(set(hyp) - set(ref)), DER_percent=der, **tot)
    if a.per_file:
        out['per_file'] = {u: dict(c, DER=100 * (c['miss'] + c['fa'] + c['conf']) / c['total'] if c['total'] else None) for u, c in per.items()}
    print(json.dumps(out))


if __name__ == '__main__':
    main()
