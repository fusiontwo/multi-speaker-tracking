#!/usr/bin/env python3
"""Independent re-score of stored LS-EEND predictions (re-audit; no pyannote, no LS-EEND import).

Implements the released metrics.py semantics with the README's AMI setting (collar 0, no median filter):
  reference = Kaldi segments/utt2spk at 10 ms frames (np.rint(t*8000/80)), recording truncated to
  10*int(int(dur*8000/80)/10) frames (dataset chunking, use_last_samples), EEND slice semantics;
  hypothesis = T_hat > 0.5 at 100 ms, each frame repeated 10 times;
  DER = (miss + FA + confusion) / reference speaker-frames, optimal 1:1 mapping per recording.
Also reports a continuous-time DER (reference segments in seconds, hypothesis 100 ms frames) and the
100 ms-frame count (reference subsampled [::10]) for comparison.
Usage: lseend_rescore.py <run_folder> [<preds_h5_folder>]
"""
import sys, os, json, glob, hashlib
from collections import defaultdict
import numpy as np
import h5py
from scipy.optimize import linear_sum_assignment


def der_frames(R, H):
    """R: (T, nr) bool, H: (T, nh) bool."""
    R = R.astype(np.int64); H = H.astype(np.int64)
    nr = R.sum(1); nh = H.sum(1)
    if R.shape[1] and H.shape[1]:
        M = R.T @ H
        a, b = linear_sum_assignment(-M)
        correct = sum(M[i, j] for i, j in zip(a, b))
    else:
        correct = 0
    total = int(nr.sum())
    miss = int(np.maximum(nr - nh, 0).sum()); fa = int(np.maximum(nh - nr, 0).sum())
    conf = int(np.minimum(nr, nh).sum() - correct)
    return dict(total=total, miss=miss, fa=fa, conf=conf)


def main():
    run = sys.argv[1].rstrip('/')
    h5dir = sys.argv[2] if len(sys.argv) > 2 else run
    seg = defaultdict(list)
    u2s = dict(l.split() for l in open(run + '/utt2spk') if l.strip())
    for l in open(run + '/segments'):
        p = l.split()
        if len(p) == 4:
            seg[p[1]].append((u2s[p[0]], float(p[2]), float(p[3])))
    dur = {l.split()[0]: float(l.split()[1]) for l in open(run + '/reco2dur') if l.strip()}
    rate, shift, sub = 8000, 80, 10
    tot10 = dict(total=0, miss=0, fa=0, conf=0); tot100 = dict(total=0, miss=0, fa=0, conf=0)
    cont = dict(total=0.0, err=0.0)
    hashes = {}
    for rec in sorted(dur):
        data_len = int(int(dur[rec] * rate / shift) / sub)
        ed = data_len * sub
        spks = sorted({s for s, _, _ in seg[rec]})
        T = np.zeros((ed, len(spks)), dtype=bool)
        for s, st, et in seg[rec]:
            sf_ = int(np.rint(st * rate / shift)); ef = int(np.rint(et * rate / shift))
            rs = sf_ if (0 <= sf_ < ed) else None
            re_ = ef if (0 < ef <= ed) else None
            if rs is not None or re_ is not None:
                T[rs:re_, spks.index(s)] = True
        f = os.path.join(h5dir, rec + '.h5')
        with open(f, 'rb') as fh:
            hashes[rec] = hashlib.sha256(fh.read()).hexdigest()
        P = h5py.File(f, 'r')['T_hat'][:]
        assert P.shape[0] == data_len, (rec, P.shape, data_len)
        Hb = P > 0.5
        H10 = np.repeat(Hb, sub, axis=0)
        c = der_frames(T, H10)
        for k in tot10: tot10[k] += c[k]
        c2 = der_frames(T[::sub], Hb)
        for k in tot100: tot100[k] += c2[k]
    d10 = 100 * (tot10['miss'] + tot10['fa'] + tot10['conf']) / tot10['total']
    d100 = 100 * (tot100['miss'] + tot100['fa'] + tot100['conf']) / tot100['total']
    print(json.dumps(dict(run=run, h5dir=h5dir, recordings=len(dur), metrics_py_10ms_DER=d10, components_10ms=tot10,
                          frames100ms_DER=d100, components_100ms=tot100,
                          h5_sha256_digest=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest())))


if __name__ == '__main__':
    main()
