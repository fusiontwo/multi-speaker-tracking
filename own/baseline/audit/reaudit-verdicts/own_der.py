#!/usr/bin/env python3
"""Independent exact DER (collar 0, overlap scored, UEM-restricted, optimal 1:1 mapping).

Written for the re-audit; does not import pyannote. Usage:
  own_der.py <run_folder> [--hyp rttm|native] [--merge-self-overlap]
Reads <run_folder>/protocol/truth/<uri>.rttm, <run_folder>/protocol/test.uem,
and hypotheses from <run_folder>/<Protocol>.test/rttm/<uri>.rttm or native-details/<uri>.json.
"""
import sys, json, glob, os, argparse, hashlib
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment


def read_rttm(path, uri=None):
    segs = []
    for line in open(path):
        p = line.split()
        if not p or p[0] != 'SPEAKER':
            continue
        if uri is not None and p[1] != uri:
            continue
        s = float(p[3]); d = float(p[4])
        segs.append((p[7], s, s + d))
    return segs


def read_uem(path):
    uem = defaultdict(list)
    for line in open(path):
        p = line.split()
        if len(p) < 4:
            continue
        uem[p[0]].append((float(p[2]), float(p[3])))
    return uem


def merge(segs):
    by = defaultdict(list)
    for k, s, e in segs:
        by[k].append((s, e))
    out = []
    for k, iv in by.items():
        iv.sort()
        cs, ce = iv[0]
        for s, e in iv[1:]:
            if s <= ce:
                ce = max(ce, e)
            else:
                out.append((k, cs, ce)); cs, ce = s, e
        out.append((k, cs, ce))
    return out


def file_components(ref, hyp, uem):
    """ref, hyp: lists of (label, start, end); uem: list of (start, end)."""
    rl = sorted({k for k, _, _ in ref}); hl = sorted({k for k, _, _ in hyp})
    ri = {k: i for i, k in enumerate(rl)}; hi = {k: i for i, k in enumerate(hl)}
    # events
    pts = set()
    for _, s, e in ref: pts.add(s); pts.add(e)
    for _, s, e in hyp: pts.add(s); pts.add(e)
    for s, e in uem: pts.add(s); pts.add(e)
    pts = sorted(pts)
    idx = {t: i for i, t in enumerate(pts)}
    n = len(pts)
    # difference arrays per speaker over elementary intervals
    R = np.zeros((len(rl), n), dtype=np.int32)
    H = np.zeros((len(hl), n), dtype=np.int32)
    U = np.zeros(n, dtype=np.int32)
    for k, s, e in ref:
        if e > s:
            R[ri[k], idx[s]] += 1; R[ri[k], idx[e]] -= 1
    for k, s, e in hyp:
        if e > s:
            H[hi[k], idx[s]] += 1; H[hi[k], idx[e]] -= 1
    for s, e in uem:
        if e > s:
            U[idx[s]] += 1; U[idx[e]] -= 1
    R = np.cumsum(R, axis=1)[:, :-1]; H = np.cumsum(H, axis=1)[:, :-1]; U = np.cumsum(U)[:-1]
    dt = np.diff(np.array(pts, dtype=np.float64))
    w = dt * (U > 0)
    if len(rl) and len(hl):
        M = np.minimum(R[:, None, :], H[None, :, :]) @ w if len(rl) * len(hl) * len(w) < 4e8 else None
        if M is None:
            M = np.zeros((len(rl), len(hl)))
            for a in range(len(rl)):
                M[a] = np.minimum(R[a][None, :], H) @ w
        ra, hb = linear_sum_assignment(-M)
        correct = np.zeros_like(w)
        for a, b in zip(ra, hb):
            if M[a, b] > 0:
                correct += np.minimum(R[a], H[b])
    else:
        correct = np.zeros_like(w)
    nr = R.sum(axis=0) if len(rl) else np.zeros_like(w)
    nh = H.sum(axis=0) if len(hl) else np.zeros_like(w)
    total = float(nr @ w)
    miss = float(np.maximum(nr - nh, 0) @ w)
    fa = float(np.maximum(nh - nr, 0) @ w)
    conf = float((np.minimum(nr, nh) - correct) @ w)
    return dict(total=total, miss=miss, fa=fa, conf=conf, n_ref_spk=len(rl), n_hyp_spk=len(hl))


def self_overlap(segs):
    by = defaultdict(list)
    for k, s, e in segs:
        by[k].append((s, e))
    tot = 0.0
    for k, iv in by.items():
        iv.sort(); ce = -1e18
        for s, e in iv:
            if s < ce:
                tot += min(ce, e) - s
            ce = max(ce, e)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--hyp', default='rttm', choices=('rttm', 'native'))
    ap.add_argument('--merge-self-overlap', action='store_true')
    ap.add_argument('--truth-dir'); ap.add_argument('--uem')
    a = ap.parse_args()
    run = a.run.rstrip('/')
    prot = glob.glob(run + '/Eval*.SpeakerDiarization.Benchmark.test')
    assert len(prot) == 1, prot
    hypdir = prot[0] + '/rttm'
    truth = a.truth_dir or run + '/protocol/truth'
    uem = read_uem(a.uem or run + '/protocol/test.uem')
    uris = [l.strip() for l in open(run + '/protocol/test.lst') if l.strip()]
    tot = dict(total=0.0, miss=0.0, fa=0.0, conf=0.0)
    per = {}
    selfov_ref = 0.0
    for u in uris:
        ref = read_rttm(os.path.join(truth, u + '.rttm'), u)
        selfov_ref += self_overlap(ref)
        if a.hyp == 'rttm':
            hyp = read_rttm(os.path.join(hypdir, u + '.rttm'), u)
        else:
            d = json.load(open(os.path.join(run, 'native-details', u + '.json')))
            hyp = [(str(x[3]), float(x[0]), float(x[1])) for x in d["segments"]]
        if a.merge_self_overlap:
            ref = merge(ref); hyp = merge(hyp)
        c = file_components(ref, hyp, uem[u])
        per[u] = c
        for k in tot:
            tot[k] += c[k]
    der = 100 * (tot['miss'] + tot['fa'] + tot['conf']) / tot['total']
    print(json.dumps(dict(run=run, hyp=a.hyp, merged=a.merge_self_overlap, files=len(uris), DER_percent=der,
                          ref_self_overlap_s=selfov_ref, **tot)))


if __name__ == '__main__':
    main()
