"""Paired, analysis-only uncertainty for a threshold selected on the same scored cohort."""

import numpy as np
import pandas as pd

from context import OUT, POLICIES, UNKNOWN
from statistics_eval import resamples


def curve_at_cap(data, weights, group_indices, mode, cap):
    # Incorporate all scores tied at a threshold in a single step; never split a tied group.
    pos = data.label.eq("DISTINCT").to_numpy()
    levels, idx = np.unique(-data[mode].to_numpy(), return_inverse=True)
    n_groups = weights.shape[1]
    pos_at = np.zeros((n_groups, len(levels)))
    neg_at = np.zeros_like(pos_at)
    np.add.at(pos_at, (group_indices[pos], idx[pos]), 1)
    np.add.at(neg_at, (group_indices[~pos], idx[~pos]), 1)
    tp = (weights @ pos_at).cumsum(1)
    fp = (weights @ neg_at).cumsum(1)
    p = tp[:, -1]
    n = fp[:, -1]
    # An all-reject operating point always exists.
    within = fp <= np.floor(n * cap)[:, None]
    best = np.where(within, tp, 0).max(1)
    recall = np.divide(best, p, out=np.full_like(best, np.nan), where=(p > 0) & (n > 0))
    return recall


def main():
    scores = pd.read_csv(OUT / "candidate_scores.csv.gz", float_precision="round_trip")
    test = scores.query("dataset=='libricss' and model=='directional' and purged_keep and split=='test'")
    other = pd.read_csv(OUT / "known_meeting_mixtures.csv")
    fresh = pd.read_csv(OUT / "official_train_constructed.csv")
    summaries = []
    for name, q, col in [
        ("LibriCSS original", test.assign(label=test.original), "parent"),
        ("LibriCSS expanded", test, "parent"),
        ("NOTSOFAR constructed, 100 meetings", other, "session"),
        ("NOTSOFAR constructed, 72 meetings", fresh, "session"),
    ]:
        known = q[q.label != UNKNOWN]
        indices, clusters = pd.factorize(known[col], sort=True)
        n = len(clusters)
        weights = np.vstack([np.ones(n), resamples(n, "oracle/" + name)])
        results = {m: curve_at_cap(known, weights, indices, m, 0.10) for m in POLICIES}
        results["Combined minus acoustic"] = results[POLICIES[-1]] - results[POLICIES[0]]
        for mode, rec in results.items():
            lo, hi = np.nanquantile(rec[1:], [0.025, 0.975])
            summaries.append(
                dict(
                    evaluation="Oracle Operating Point",
                    cohort=name,
                    policy=mode,
                    far_cap=0.10,
                    positives=int(sum(known.label == "DISTINCT")),
                    negatives=int(sum(known.label != "DISTINCT")),
                    recall_or_paired_delta=rec[0],
                    cluster_lower95=lo,
                    cluster_upper95=hi,
                    cluster_unit=col,
                )
            )
    pd.DataFrame(summaries).to_csv(OUT / "oracle_intervals.csv", index=False)


if __name__ == "__main__":
    main()
