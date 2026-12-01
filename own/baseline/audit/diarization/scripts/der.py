"""Independent exact (interval-based) DER scorer written for this audit.

No pyannote / dscore / md-eval code is used. Definitions follow NIST md-eval / pyannote.metrics:
  - same-speaker overlapping turns are merged (union) per speaker;
  - scoring restricted to a UEM (list of [start, end) intervals per file);
  - collar 0, overlapped speech scored;
  - optimal one-to-one speaker mapping (Hungarian) maximising co-occurrence time;
  - miss = sum d*max(0, nref-nhyp); fa = sum d*max(0, nhyp-nref);
    confusion = sum d*min(nref, nhyp) - mapped co-occurrence; total = sum d*nref.
"""
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment


def load_rttm(path, keep_uris=None):
    """Return dict uri -> dict spk -> list[(start, end)]. Lines that are not SPEAKER are ignored."""
    out = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0] != 'SPEAKER':
                continue
            uri, onset, dur, spk = parts[1], float(parts[3]), float(parts[4]), parts[7]
            if keep_uris is not None and uri not in keep_uris:
                continue
            if dur <= 0:
                continue
            out[uri][spk].append((onset, onset + dur))
    return out


def merge(intervals):
    iv = sorted(intervals)
    res = []
    for s, e in iv:
        if res and s <= res[-1][1]:
            if e > res[-1][1]:
                res[-1][1] = e
        else:
            res.append([s, e])
    return [(s, e) for s, e in res]


def _activity(boundaries, intervals):
    """0/1 activity over elementary intervals [b_k, b_k+1) for a union of intervals whose ends are in boundaries."""
    act = np.zeros(len(boundaries), dtype=np.int64)
    if intervals:
        s = np.searchsorted(boundaries, [a for a, _ in intervals])
        e = np.searchsorted(boundaries, [b for _, b in intervals])
        np.add.at(act, s, 1)
        np.add.at(act, e, -1)
    return (np.cumsum(act)[:-1] > 0).astype(np.float64)


def score_file(ref, hyp, uem):
    """ref/hyp: dict spk -> list of (s,e); uem: list of (s,e). Returns components in seconds."""
    uem = merge(uem)
    ref = {k: merge(v) for k, v in ref.items()}
    hyp = {k: merge(v) for k, v in hyp.items()}
    # crop to uem
    def crop(d):
        out = {}
        for k, v in d.items():
            c = []
            for s, e in v:
                for us, ue in uem:
                    a, b = max(s, us), min(e, ue)
                    if b > a:
                        c.append((a, b))
            if c:
                out[k] = merge(c)
        return out
    ref, hyp = crop(ref), crop(hyp)
    pts = set()
    for d in (ref, hyp):
        for v in d.values():
            for s, e in v:
                pts.add(s); pts.add(e)
    for s, e in uem:
        pts.add(s); pts.add(e)
    if not pts:
        return dict(total=0.0, miss=0.0, fa=0.0, conf=0.0, n_ref_spk=0, n_hyp_spk=0)
    b = np.array(sorted(pts), dtype=np.float64)
    d = np.diff(b)
    rk, hk = sorted(ref), sorted(hyp)
    R = np.array([_activity(b, ref[k]) for k in rk]) if rk else np.zeros((0, len(d)))
    H = np.array([_activity(b, hyp[k]) for k in hk]) if hk else np.zeros((0, len(d)))
    nr, nh = R.sum(0), H.sum(0)
    total = float((d * nr).sum())
    miss = float((d * np.maximum(0, nr - nh)).sum())
    fa = float((d * np.maximum(0, nh - nr)).sum())
    both = float((d * np.minimum(nr, nh)).sum())
    if rk and hk:
        C = (R * d) @ H.T
        ri, ci = linear_sum_assignment(-C)
        mapped = float(C[ri, ci].sum())
    else:
        mapped = 0.0
    return dict(total=total, miss=miss, fa=fa, conf=both - mapped, n_ref_spk=len(rk), n_hyp_spk=len(hk))


def score_corpus(ref_by_uri, hyp_by_uri, uem_by_uri, uris):
    per = {}
    tot = dict(total=0.0, miss=0.0, fa=0.0, conf=0.0)
    for u in uris:
        c = score_file(ref_by_uri.get(u, {}), hyp_by_uri.get(u, {}), uem_by_uri[u])
        per[u] = c
        for k in tot:
            tot[k] += c[k]
    der = 100.0 * (tot['miss'] + tot['fa'] + tot['conf']) / tot['total']
    return der, tot, per


def dscore_uem(ref_by_uri, hyp_by_uri):
    """dscore gen_uem: per file [min onset, max offset] over reference and system turns (raw, before merging)."""
    uem = {}
    for u in set(ref_by_uri) | set(hyp_by_uri):
        ons, offs = [], []
        for d in (ref_by_uri.get(u, {}), hyp_by_uri.get(u, {})):
            for v in d.values():
                for s, e in v:
                    ons.append(s); offs.append(e)
        uem[u] = [(min(ons), max(offs))]
    return uem


def load_uem(path):
    out = defaultdict(list)
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 4:
                out[p[0]].append((float(p[2]), float(p[3])))
    return out
