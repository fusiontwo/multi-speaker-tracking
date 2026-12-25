import numpy as np
from itertools import combinations
from tools.analyze_phase import clean_indices


def roc(pos, neg):
    # Tie blocks are indivisible. Interpolate the FAR/FNR crossing linearly.
    values, idx = np.unique(np.r_[pos, neg], return_inverse=True)
    p = np.bincount(idx[: len(pos)], minlength=len(values))[::-1]
    q = np.bincount(idx[len(pos) :], minlength=len(values))[::-1]
    hit = np.r_[0, p.cumsum()] / len(pos)
    fa = np.r_[0, q.cumsum()] / len(neg)
    delta = hit + fa - 1
    k = np.searchsorted(delta, 0)
    eer = fa[k - 1] + (fa[k] - fa[k - 1]) * (-delta[k - 1]) / (delta[k] - delta[k - 1])
    return np.sum(np.diff(fa) * (hit[:-1] + hit[1:]) / 2), eer


def trials(r, names, vectors):
    idx = clean_indices(r.T)
    for branch, vec in vectors.items():
        x = vec.astype(float)
        assert len(x) * 24 == len(r) and np.isfinite(x).all()
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        for i, j in combinations(range(len(names)), 2):
            a, b = idx[i], idx[j]
            neg = x[a] @ x[b].T
            for gap in [10, 250]:
                other = neg[np.abs(a[:, None] - b) >= gap]
                if not len(other):
                    continue
                pos = []
                for k, samples in [(i, a), (j, b)]:
                    t = np.cumsum(np.diff(r[:, k].astype(int), prepend=0) > 0)[
                        samples * 24
                    ]
                    mask = samples[:, None] - samples >= gap
                    same = t[:, None] == t
                    cosine = x[samples] @ x[samples].T
                    pos.append(
                        [cosine[mask], cosine[mask & same], cosine[mask & ~same]]
                    )
                for scope, u, v in zip(["all", "within", "across"], *pos):
                    if not min(len(u), len(v)):
                        continue
                    auc, eer = np.mean([roc(u, other), roc(v, other)], axis=0)
                    yield dict(
                        branch=branch,
                        speaker_a=names[i],
                        speaker_b=names[j],
                        gap_s=gap * 0.24,
                        scope=scope,
                        same_a=len(u),
                        same_b=len(v),
                        different=len(other),
                        auc=auc,
                        eer_pct=100 * eer,
                    )
