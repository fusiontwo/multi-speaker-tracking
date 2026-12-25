"""Score like-for-like cosine trials separately from the three online decoders."""

import csv
from itertools import combinations

import numpy as np
from scipy.stats import rankdata
from tools.paths import ROOT

RUN = ROOT / "logs/three_models"


def read(f):
    with f.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def auc(positive, negative):
    m, n = len(positive), len(negative)
    if min(m, n) == 0:
        return np.nan
    ranks = rankdata(np.r_[positive, negative])
    return (ranks[:m].sum() - m * (m + 1) / 2) / (m * n)


def clean_indices(ref, maximum=128):
    """Fixed 240 ms regions with exactly one continuous reference speaker."""
    n = ref.shape[1] // 24
    solo = (ref.sum(0).reshape(n, 24) == 1).all(1)
    indices = []
    for row in ref.reshape(len(ref), n, 24):
        v = np.flatnonzero(row.all(1) & solo)
        if len(v) > maximum:
            v = v[np.linspace(0, len(v) - 1, maximum, dtype=int)]
        indices.append(v)
    return indices


def probe(s, ref, labels, vectors, gap_chunks=10):
    # Same-/different-speaker trials are matched by speaker pair. Equal
    # weighting within each pair, then equal weighting across pairs.
    per_speaker = clean_indices(ref)
    ix = np.concatenate(per_speaker)
    split = np.cumsum([0] + list(map(len, per_speaker)))
    if not len(ix):
        return []
    pair_rows = []
    for branch, feat in vectors.items():
        assert len(feat) * 24 == ref.shape[1] and np.isfinite(feat).all()
        x = feat[ix].astype(float)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        gram = x @ x.T
        pos = []
        for i, v in enumerate(per_speaker):
            sl = slice(split[i], split[i + 1])
            pos.append(gram[sl, sl][v[:, None] - v[None, :] >= gap_chunks])
        for i, j in combinations(range(len(labels)), 2):
            a, b = per_speaker[i], per_speaker[j]
            neg = gram[split[i] : split[i + 1], split[j] : split[j + 1]][
                abs(a[:, None] - b[None, :]) >= gap_chunks
            ]
            if min(len(pos[i]), len(pos[j]), len(neg)) == 0:
                continue
            score = (auc(pos[i], neg) + auc(pos[j], neg)) / 2
            pair_rows.append(
                dict(
                    session=s,
                    branch=branch,
                    speaker_a=labels[i],
                    speaker_b=labels[j],
                    same_a=len(pos[i]),
                    same_b=len(pos[j]),
                    different=len(neg),
                    auc=round(float(score), 7),
                )
            )
    return pair_rows
