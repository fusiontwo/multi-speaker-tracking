"""Confusion counts and tie-aware empirical ranks with paired cluster uncertainty."""

from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import beta
from context import POLICIES, UNKNOWN, stable

METRICS = ["precision", "recall", "FAR", "AUROC", "AUPRC"]


def divide(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def binomial(k, n):
    if not n:
        return np.nan, np.nan
    return (
        0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1),
        1.0 if k == n else beta.ppf(0.975, k + 1, n - k),
    )


def resamples(n, key):
    if n == 0:
        return np.empty((1, 0))
    if n <= 4:
        draws = np.asarray(list(product(range(n), repeat=n)))
        return np.eye(n, dtype=int)[draws].sum(1)
    rng = np.random.default_rng(int(stable(key)[:8], 16))
    return rng.multinomial(n, np.full(n, 1 / n), size=1000)


def metrics(group, mode, cluster, threshold, scope):
    known = group[group.label != UNKNOWN].copy()
    accepted = group[mode].to_numpy() >= threshold
    rec = dict(
        scope=scope,
        policy=mode,
        n=len(group),
        known=len(known),
        accepted=int(accepted.sum()),
        unknown_accepted=int((accepted & (group.label == UNKNOWN).to_numpy()).sum()),
    )
    scores = known[mode].to_numpy()
    positive = (known.label == "DISTINCT").to_numpy()
    take = scores >= threshold
    tp = int(sum(take & positive))
    fp = int(sum(take & ~positive))
    pos = int(sum(positive))
    neg = len(known) - pos
    rec.update(P=pos, N=neg, TP=tp, FP=fp, TN=neg - fp, FN=pos - tp, threshold=threshold)
    for m, k, n in [("precision", tp, tp + fp), ("recall", tp, pos), ("FAR", fp, neg)]:
        rec[m + "_bin_lo"], rec[m + "_bin_hi"] = binomial(k, n)
    codes, keys = pd.factorize(known[cluster], sort=True)
    nc = len(keys)
    rec["clusters"] = nc
    if not nc:
        for m in METRICS:
            rec[m] = rec[m + "_lo"] = rec[m + "_hi"] = np.nan
        return rec, None
    levels, ix = np.unique(-scores, return_inverse=True)
    y = np.zeros((nc, len(levels)))
    n = np.zeros_like(y)
    np.add.at(y, (codes[positive], ix[positive]), 1)
    np.add.at(n, (codes[~positive], ix[~positive]), 1)
    w = np.vstack([np.ones(nc), resamples(nc, scope)])
    yy = w @ y
    nn = w @ n
    cp = yy.cumsum(1)
    cn = nn.cumsum(1)
    p = cp[:, -1]
    z = cn[:, -1]
    active = -levels >= threshold
    a = yy[:, active].sum(1)
    f = nn[:, active].sum(1)
    auc = divide((nn * (cp - 0.5 * yy)).sum(1), p * z)
    ap = divide((yy * np.nan_to_num(divide(cp, cp + cn))).sum(1), p)
    ap[(p == 0) | (z == 0)] = np.nan
    out = {}
    for m, v in zip(METRICS, [divide(a, a + f), divide(a, p), divide(f, z), auc, ap]):
        rec[m] = v[0]
        sample = v[1:]
        out[m] = sample
        useful = sample[np.isfinite(sample)]
        estimable = nc >= 2 and len(useful) > 0
        if m in ("AUROC", "AUPRC"):
            estimable = estimable and (y.sum(1) > 0).sum() >= 2 and (n.sum(1) > 0).sum() >= 2
        rec[m + "_lo"], rec[m + "_hi"] = (
            np.quantile(useful, [0.025, 0.975]) if estimable else (np.nan, np.nan)
        )
    return rec, out


def evaluate(group, thresholds, cluster, scope):
    rows = []
    samples = []
    for mode in POLICIES:
        result, boot = metrics(group, mode, cluster, thresholds[mode], scope)
        rows.append(result)
        samples.append(boot)
    paired = dict(scope=scope)
    for m in METRICS:
        paired[m] = rows[-1][m] - rows[0][m]
        if samples[0] is not None and samples[-1] is not None and rows[0]["clusters"] >= 2:
            delta = samples[-1][m] - samples[0][m]
            delta = delta[np.isfinite(delta)]
        else:
            delta = []
        paired[m + "_lo"], paired[m + "_hi"] = (
            np.quantile(delta, [0.025, 0.975]) if len(delta) else (np.nan, np.nan)
        )
    return rows, paired
