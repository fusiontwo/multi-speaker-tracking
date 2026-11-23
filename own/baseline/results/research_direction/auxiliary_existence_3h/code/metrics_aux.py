"""All operating-point and retrospective fixed-FAR estimands, including denominators and parent clustering."""

import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from auxlib import MODES, OUT, SEED, digest, read, save
from fit_aux import cut_at_far

FARS = [0.05, 0.10, 0.20]


def div(a, b):
    return float(a / b) if b else None


def metrics(d, mode):
    known = d[d.label != "UNVERIFIABLE"]
    y = known.label.eq("DISTINCT").to_numpy()
    v = known.score.to_numpy()
    a = known.decision.eq("ACCEPT").to_numpy()
    p = int(y.sum())
    n = len(y) - p
    tp = int((a & y).sum())
    fp = int((a & ~y).sum())
    unknown = d[d.label == "UNVERIFIABLE"]
    au = int((unknown.decision == "ACCEPT").sum())
    accepted = int((d.decision == "ACCEPT").sum())
    z = dict(
        rows=len(d),
        known=len(y),
        distinct=p,
        negative=n,
        unverifiable=len(unknown),
        accepted=accepted,
        accepted_unverifiable=au,
        TP=tp,
        FP=fp,
        TN=n - fp,
        FN=p - tp,
        precision=div(tp, tp + fp),
        recall=div(tp, p),
        FAR=div(fp, n),
        FRR=div(p - tp, p),
        AUROC=float(roc_auc_score(y, v)) if p and n else None,
        AUPRC=float(average_precision_score(y, v)) if p and n else None,
        precision_bound_low=div(tp, accepted),
        precision_bound_high=div(tp + au, accepted),
    )
    if mode == "No Verification" or not p or not n:
        z.update({f"recall_at_far{int(c * 100)}": None for c in FARS})
    else:
        for c in FARS:
            h = cut_at_far(y, v, c)
            k = v >= h
            z.update(
                {
                    f"recall_at_far{int(c * 100)}": div(int((k & y).sum()), p),
                    f"matched_fp{int(c * 100)}": int((k & ~y).sum()),
                    f"matched_tp{int(c * 100)}": int((k & y).sum()),
                }
            )
    return z


def at_far(d, column, cap):
    y = d.label.eq("DISTINCT").to_numpy()
    v = d[column].to_numpy()
    if y.all() or not y.any():
        return np.nan
    return float((v[y] >= cut_at_far(y, v, cap)).mean())


def contrasts(pooled, group="parent"):
    paired = (
        pooled[pooled.label != "UNVERIFIABLE"]
        .pivot(index=["id", group, "label"], columns="policy", values="score")
        .reset_index()
    )
    pieces = [x for _, x in paired.groupby(group)]
    positives = paired.label.eq("DISTINCT")
    if len(pieces) < 2 or not positives.any() or positives.all():
        return []
    rows = []
    rng = np.random.default_rng(SEED)
    draws = (
        list(itertools.product(range(len(pieces)), repeat=len(pieces)))
        if len(pieces) <= 4
        else rng.integers(0, len(pieces), (1500, len(pieces))).tolist()
    )
    # Arrays keep paired-cluster resampling cheap enough to reproduce on CPU.
    arrays = [
        (
            q.label.eq("DISTINCT").to_numpy(),
            q["Acoustic-only"].to_numpy(),
            q["Acoustic + Spatial"].to_numpy(),
        )
        for q in pieces
    ]

    def get(indices, c):
        y, a, b = (np.concatenate([arrays[i][j] for i in indices]) for j in range(3))
        if not y.any() or y.all():
            return np.nan
        return float((b[y] >= cut_at_far(y, b, c)).mean() - (a[y] >= cut_at_far(y, a, c)).mean())

    for cap in FARS:
        full = get(range(len(pieces)), cap)
        boot = np.array([get(u, cap) for u in draws])
        loo = [get([j for j in range(len(pieces)) if j != i], cap) for i in range(len(pieces))]
        valid = boot[np.isfinite(boot)]
        rows.append(
            dict(
                target_FAR=cap,
                delta_recall=full,
                ci025=float(np.quantile(valid, 0.025)),
                ci975=float(np.quantile(valid, 0.975)),
                bootstrap_draws=len(draws),
                valid_draws=len(valid),
                independent_recording_parents=len(pieces),
                leave_one_parent_out=[v if np.isfinite(v) else None for v in loo],
            )
        )
    return rows


def main():
    pred = pd.read_csv(OUT / "predictions.csv")
    labels = pd.read_csv(OUT / "labels.csv")
    assert digest(OUT / "predictions.csv") == read(OUT / "prediction_seal.json")["predictions"]
    d = pred.merge(
        labels[["id", "label", "leading_owner_label", "legacy_primary", "legacy_aux"]],
        on="id",
        validate="many_to_one",
    )
    frame = []
    summary = {}
    comparisons = {}
    for split in ["train", "dev", "test"]:
        for model in ["directional", "SpatialNet", "MCA-local"]:
            for include, name in [(True, "source_purged"), (False, "all_recordings")]:
                q = d[(d.dataset == "libricss") & (d.split == split) & (d.model == model)]
                if include:
                    q = q[q.purged_keep]
                if q.empty:
                    continue
                key = f"{split}/{model}/{name}"
                summary[key] = {}
                for m in MODES:
                    z = metrics(q[q.policy == m], m)
                    summary[key][m] = z
                    frame.append(dict(split=split, model=model, cohort=name, policy=m, **z))
                if split == "test" and include:
                    comparisons[key] = contrasts(q)
    # Conditional-on-attribution sensitivity. These are label definitions, not new verifier policies.
    sens = []
    q = d[
        (d.dataset == "libricss") & (d.split == "test") & d.purged_keep & (d.model == "directional")
    ].copy()
    for method in ["certified", "leading_owner", "earlier_envelope"]:
        g = q.copy()
        if method == "leading_owner":
            g["label"] = g.leading_owner_label
        if method == "earlier_envelope":
            known = (g.legacy_primary >= 0) & (g.legacy_aux >= 0)
            g["label"] = np.where(
                known, np.where(g.legacy_primary == g.legacy_aux, "LEAKAGE", "DISTINCT"), "UNVERIFIABLE"
            )
        for m in MODES:
            sens.append(dict(witness=method, policy=m, **metrics(g[g.policy == m], m)))
    distribution = (
        labels.groupby(["dataset", "model", "split", "label"]).size().rename("n").reset_index()
    )
    distribution["fraction"] = distribution.n / distribution.groupby(
        ["dataset", "model", "split"]
    ).n.transform("sum")
    distribution.to_csv(OUT / "label_distribution.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "witness_sensitivity.csv", index=False)
    pd.DataFrame(frame).to_csv(OUT / "comparison.csv", index=False)
    save(
        OUT / "metrics.json",
        dict(
            target="Confirmed additional source against leakage/observable artifact. Unverifiable cases excluded from supervised metrics.",
            operating="A single threshold per family fixed on source-purged development; retrospective ROC uses test negatives only to measure attainable recall. Never deploy test ROC threshold.",
            groups=summary,
            paired_comparisons=comparisons,
        ),
    )


if __name__ == "__main__":
    main()
