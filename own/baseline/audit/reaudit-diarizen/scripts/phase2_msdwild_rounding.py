"""Explain the 5e-5 pp gap between the own exact DER and dscore on MSDWild: dscore writes every turn with 3 decimals before md-eval
(scorelib/rttm.py:80-109 write_rttm n_digits=3), and only the MSDWild reference has 6-decimal times. Re-compute the own DER with
onset and duration rounded as format_float does. Usage: <python with numpy/scipy> -I phase2_msdwild_rounding.py <artifacts> <out.json>"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

root, out = Path(sys.argv[1]), Path(sys.argv[2])


def load(paths, digits=None):
    turns = defaultdict(list)
    for p in paths:
        for l in Path(p).read_text().splitlines():
            f = l.split()
            if f and f[0] == 'SPEAKER':
                s, d = float(f[3]), float(f[4])
                if digits is not None:
                    s, d = float(f'{s:.{digits}f}'), float(f'{d:.{digits}f}')
                if d > 0:
                    turns[f[1]].append((s, s + d, f[7]))
    return turns


def der(ref, hyp):  # same as scripts/rescore_ami.py
    tot = miss = fa = conf = 0.0
    for uri in sorted(set(ref) | set(hyp)):
        R, H = ref.get(uri, []), hyp.get(uri, [])
        pts = sorted({*[t[0] for t in R + H], *[t[1] for t in R + H]})
        rs = sorted({t[2] for t in R}); hs = sorted({t[2] for t in H})
        ri = {s: i for i, s in enumerate(rs)}; hi_ = {s: i for i, s in enumerate(hs)}
        evr = defaultdict(list); evh = defaultdict(list)
        for s, e, k in R: evr[s].append((k, 1)); evr[e].append((k, -1))
        for s, e, k in H: evh[s].append((k, 1)); evh[e].append((k, -1))
        cr = defaultdict(int); ch = defaultdict(int); segs = []
        O = np.zeros((len(rs), len(hs)))
        for a, b in zip(pts[:-1], pts[1:]):
            for k, v in evr.get(a, []): cr[k] += v
            for k, v in evh.get(a, []): ch[k] += v
            A = [k for k, v in cr.items() if v > 0]; B = [k for k, v in ch.items() if v > 0]
            segs.append((b - a, A, B))
            for x in A:
                for y in B:
                    O[ri[x], hi_[y]] += b - a
        mapping = {}
        if len(rs) and len(hs):
            r_i, c_i = linear_sum_assignment(-O)
            mapping = {rs[i]: hs[j] for i, j in zip(r_i, c_i) if O[i, j] > 0}
        for d, A, B in segs:
            tot += d * len(A); miss += d * max(0, len(A) - len(B)); fa += d * max(0, len(B) - len(A))
            conf += d * (min(len(A), len(B)) - sum(1 for x in A if mapping.get(x) in B))
    return 100 * (miss + fa + conf) / tot


res = {}
ref = root / 'data/diarization-benchmarks/msdwild/rttm'
for name in ('diarizen-b32-msdwild', 'diarizen-v2-b32-msdwild'):
    hyps = sorted((root / 'outputs' / name).glob('*.rttm'))
    stored = next(float(l.split()[3]) for l in (root / 'outputs' / name / 'dscore.txt').read_text().splitlines() if 'OVERALL' in l)
    exact = der(load([ref]), load(hyps))
    rounded = der(load([ref], 3), load(hyps, 3))
    res[name] = dict(dscore=stored, own_exact=exact, own_rounded_3_decimals=rounded, exact_minus_dscore=exact - stored,
                     rounded_minus_dscore=rounded - stored)
    print(name, res[name], flush=True)
out.write_text(json.dumps(res, indent=1))
