"""Finite-cluster sensitivity of the prespecified pooled matched-FAR contrast."""

from itertools import product

import numpy as np
import pandas as pd

from auxlib import OUT, save
from validate_aux import ranking


def check(frame):
    scores = frame.pivot(index=["id", "parent", "label"], columns="policy", values="score").reset_index()
    parent = scores.parent.to_numpy()
    groups = np.unique(parent)
    positive = scores.label.eq("DISTINCT").to_numpy()
    acoustic = scores["Acoustic-only"].to_numpy()
    both = scores["Acoustic + Spatial"].to_numpy()

    def difference(first, second):
        return (ranking(second, positive, 0.10)[2] - ranking(first, positive, 0.10)[2]) / positive.sum()

    observed = difference(acoustic, both)
    null = []
    for switches in product([False, True], repeat=len(groups)):
        switch = np.isin(parent, groups[np.array(switches)])
        null.append(difference(np.where(switch, both, acoustic), np.where(switch, acoustic, both)))
    return dict(
        parents=[int(g) for g in groups],
        allowed_fp=int((~positive).sum() // 10),
        observed=float(observed),
        score_exchange_deltas=null,
        one_sided=float(np.mean(np.array(null) >= observed - 1e-12)),
        two_sided=float(np.mean(np.abs(null) >= abs(observed) - 1e-12)),
    )


if __name__ == "__main__":
    p = pd.read_csv(OUT / "predictions.csv")
    labels = pd.read_csv(OUT / "labels.csv", usecols=["id", "label"])
    v = p[p.purged_keep & (p.split == "test")].merge(labels, on="id", validate="many_to_one")
    v = v[v.label != "UNVERIFIABLE"]
    save(
        OUT / "cluster_check.json",
        dict(
            hypothesis="Exchangeability of the two fixed score vectors within each recording parent; exploratory two-sided swap test at the prespecified 10% FAR allowance. Four independent signs.",
            cohorts={model: check(t) for model, t in v.groupby("model")},
        ),
    )
