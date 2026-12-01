"""Independent DER implementation (NIST definition: collar 0, overlapping speech scored, optimal one-to-one speaker mapping
per file maximising matched time; per-speaker overlapping turns merged, as dscore/md-eval do). No repository code is used.

    python3 independent_der.py REF HYP [--uem UEM] [--exclude-ref-speaker NAME]
REF/HYP: an RTTM file or a directory of *.rttm.  Prints JSON with corpus DER and components.
"""
import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path


def load_rttm(path, exclude=()):
    files = [path] if path.is_file() else sorted(path.glob('*.rttm'))
    turns = defaultdict(lambda: defaultdict(list))
    for f in files:
        for line in f.read_text().splitlines():
            p = line.split()
            if not p or p[0] != 'SPEAKER':
                continue
            uri, onset, dur, spk = p[1], float(p[3]), float(p[4]), p[7]
            if spk in exclude or dur <= 0:
                continue
            turns[uri][spk].append((onset, onset + dur))
    return {u: {s: merge(v) for s, v in d.items()} for u, d in turns.items()}


def merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def hungarian_min(cost):
    """Exact minimum-cost assignment of every row to a distinct column (rows <= columns); returns the minimum total."""
    n, m = len(cost), len(cost[0])
    INF = float('inf')
    u, v, p, way = [0.0]*(n+1), [0.0]*(m+1), [0]*(m+1), [0]*(m+1)
    for i in range(1, n+1):
        p[0], j0 = i, 0
        minv, used = [INF]*(m+1), [False]*(m+1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m+1):
                if not used[j]:
                    cur = cost[i0-1][j-1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m+1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return sum(cost[p[j]-1][j-1] for j in range(1, m+1) if p[j])


def load_uem(path):
    uem = defaultdict(list)
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) >= 4:
            uem[p[0]].append((float(p[2]), float(p[3])))
    return {u: merge(v) for u, v in uem.items()}


def clip(iv, region):
    out = []
    for a, b in iv:
        for c, d in region:
            lo, hi = max(a, c), min(b, d)
            if hi > lo:
                out.append((lo, hi))
    return merge(out)


def score_file(ref, hyp, region=None):
    if region is not None:
        ref = {s: clip(v, region) for s, v in ref.items()}
        hyp = {s: clip(v, region) for s, v in hyp.items()}
    events = []
    for side, table in (('r', ref), ('h', hyp)):
        for spk, iv in table.items():
            for a, b in iv:
                events.append((a, 1, side, spk))
                events.append((b, -1, side, spk))
    events.sort(key=lambda e: e[0])
    active = {'r': set(), 'h': set()}
    ov = defaultdict(float)
    tot = miss = fa = both = 0.0
    i, n, prev = 0, len(events), None
    while i < n:
        t = events[i][0]
        if prev is not None and t > prev:
            d = t - prev
            R, H = active['r'], active['h']
            nr, nh = len(R), len(H)
            tot += d * nr
            miss += d * max(0, nr - nh)
            fa += d * max(0, nh - nr)
            both += d * min(nr, nh)
            for r in R:
                for h in H:
                    ov[(r, h)] += d
        while i < n and events[i][0] == t:
            _, delta, side, spk = events[i]
            (active[side].add if delta > 0 else active[side].discard)(spk)
            i += 1
        prev = t
    rs, hs = sorted(ref), sorted(hyp)
    best = 0.0
    if rs and hs:
        rows, cols = (rs, hs) if len(rs) <= len(hs) else (hs, rs)
        get = (lambda a, b: ov[(a, b)]) if rows is rs else (lambda a, b: ov[(b, a)])
        if len(rows) * len(cols) <= 64 and len(rows) <= 4:
            for perm in itertools.permutations(cols, len(rows)):
                best = max(best, sum(get(a, b) for a, b in zip(rows, perm)))
        else:
            best = -hungarian_min([[-get(a, b) for b in cols] for a in rows])
    conf = both - best
    return dict(total=tot, miss=miss, fa=fa, conf=conf, ref_speakers=len(rs), hyp_speakers=len(hs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ref', type=Path)
    ap.add_argument('hyp', type=Path)
    ap.add_argument('--uem', type=Path)
    ap.add_argument('--exclude-ref-speaker', action='append', default=[])
    a = ap.parse_args()
    ref = load_rttm(a.ref, set(a.exclude_ref_speaker))
    hyp = load_rttm(a.hyp)
    uem = load_uem(a.uem) if a.uem else None
    uris = sorted(set(ref) | set(hyp)) if uem is None else sorted(uem)
    agg = defaultdict(float)
    per = {}
    for u in uris:
        s = score_file(ref.get(u, {}), hyp.get(u, {}), uem.get(u) if uem else None)
        per[u] = s
        for k in ('total', 'miss', 'fa', 'conf'):
            agg[k] += s[k]
    der = 100 * (agg['miss'] + agg['fa'] + agg['conf']) / agg['total']
    print(json.dumps(dict(ref=str(a.ref), hyp=str(a.hyp), uem=str(a.uem) if a.uem else None, files=len(uris),
                          hyp_files=len(hyp), ref_files=len(ref), DER_percent=der,
                          components={k: agg[k] for k in ('total', 'miss', 'fa', 'conf')},
                          excluded_ref_speakers=a.exclude_ref_speaker)))


if __name__ == '__main__':
    main()
