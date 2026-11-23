"""Apply original and independently dev-recalibrated thresholds to unchanged model scores."""

from math import comb
import numpy as np
import pandas as pd
from scipy.stats import beta
from context import OUT, POLICIES, PRE, load, write
from auxlib import digest
from verify_aux import score_table
from statistics_eval import evaluate


def capthreshold(negative, cap=0.1):
    scores = np.sort(np.asarray(negative))[::-1]
    return float(np.nextafter(scores[int(np.floor(len(scores) * cap))], np.inf))


def all_scores():
    f = pd.read_csv(PRE / "features.csv")
    p = pd.read_csv(PRE / "predictions.csv")
    labels = pd.read_csv(PRE / "labels.csv")
    weights = load(PRE / "verifier.json")
    thresholds = {}
    for mode in POLICIES:
        score, _ = score_table(f, weights, mode)
        stored = p[p.policy == mode].set_index("id").loc[f.id]
        th = weights["models"][mode]["threshold"]
        assert np.max(np.abs(score - stored.score.to_numpy())) < 1e-8
        assert np.array_equal(score >= th, stored.decision.eq("ACCEPT"))
        f[mode] = score
        thresholds[mode] = th
    d = pd.read_csv(OUT / "adjudication.csv")
    extras = [c for c in d if c not in f or c == "id"]
    f = f.merge(d[extras], on="id", how="left", validate="one_to_one")
    f = f.merge(
        labels[["id", "label", "annotated_overlap_s", "aux_rms_dbfs", "primary_rms_dbfs", "reason"]],
        on="id",
        suffixes=("", "_archived"),
        validate="one_to_one",
    )
    f["label"] = f.label.fillna(f.label_archived)
    f["original"] = f.original.fillna(f.label_archived)
    return f, thresholds


def main():
    f, frozen = all_scores()
    directional = f.query("model=='directional' and dataset=='libricss'").copy()
    eligible = directional[directional.purged_keep]
    dev = eligible[eligible.split == "dev"]
    test = eligible[eligible.split == "test"]
    calibrated = {}
    cal = []
    for mode in POLICIES:
        for label, name in [("original", "archived"), ("label", "expanded")]:
            neg = dev[dev[label].isin(["LEAKAGE", "ARTIFACT"])]
            th = capthreshold(neg[mode])
            n = len(neg)
            fp = int((neg[mode] >= th).sum())
            if name == "archived":
                assert th == frozen[mode]
            else:
                calibrated[mode] = th
            ranks = [k for k in range(n) if beta.ppf(0.95, k + 1, n - k) <= 0.10]
            cal.append(
                dict(
                    policy=mode,
                    labels=name,
                    n_negative=n,
                    dev_fp=fp,
                    threshold=th,
                    positives=int((dev[label] == "DISTINCT").sum()),
                    dev_tp=int(((dev[label] == "DISTINCT") & (dev[mode] >= th)).sum()),
                    iid_upper_onesided95=beta.ppf(0.95, fp + 1, n - fp),
                    tolerance_feasible=bool(ranks),
                    tolerance_max_allowed=max(ranks) if ranks else np.nan,
                )
            )
    pd.DataFrame(cal).to_csv(OUT / "dev_calibration.csv", index=False)
    for mode in POLICIES:
        f[mode + "_frozen"] = f[mode] >= frozen[mode]
        f[mode + "_recalibrated"] = f[mode] >= calibrated[mode]
    f.to_csv(OUT / "candidate_scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summaries = []
    paired = []
    sessions = []
    bins = []
    oracles = []

    def assess(q, name, cluster="parent", session=False):
        for kind, ths in [("frozen", frozen), ("expanded_dev", calibrated)]:
            r, d = evaluate(q, ths, cluster, name)
            for row in r:
                row.update(rule=kind, cluster_unit=cluster, estimand="reference-adjudicated candidates")
                if (
                    name.startswith("meeting/")
                    or name in ["notsofar/historical95", "notsofar/other_meetings"]
                ) and not row["P"]:
                    row["estimand"] = (
                        "acceptance on reference-supported negatives; natural precision unidentified"
                    )
                    for key in [
                        "precision",
                        "precision_lo",
                        "precision_hi",
                        "precision_bin_lo",
                        "precision_bin_hi",
                    ]:
                        row[key] = np.nan
            if (
                name.startswith("meeting/")
                or name in ["notsofar/historical95", "notsofar/other_meetings"]
            ) and not (q.label == "DISTINCT").any():
                for key in ["precision", "precision_lo", "precision_hi"]:
                    d[key] = np.nan
            if session:
                sessions.extend(r)
            else:
                summaries.extend(r)
                paired.append(dict(rule=kind, **d))

    for partition, q in eligible.groupby("split"):
        assess(q, "libricss/" + partition)
        assess(q.assign(label=q.original), "original/" + partition)
        assess(q[q.change == "added"], "new_labels/" + partition)
        for name, v in q.groupby("parent"):
            assess(v, f"parent/{name}/{partition}", "session", True)
    assess(
        eligible[eligible.split.isin(["train", "dev"]) & (eligible.change == "added")],
        "other_parents/new_labels",
    )
    for partition, q in directional.groupby("split"):
        assess(q, "all_proposals/" + partition)
    for sid, record in load(PRE / "recordings.json").items():
        if record["dataset"] != "libricss":
            continue
        q = eligible[eligible.session == sid].copy()
        q["time_block"] = (q.block // 15).astype(int)
        assess(q, "recording/" + sid, "time_block", True)
    for backend in ["SpatialNet", "MCA-local"]:
        q = f[(f.model == backend) & f.purged_keep]
        for partition, v in q.groupby("split"):
            assess(v, backend + "/" + partition)
        for parent, v in q.groupby("parent"):
            assess(v, f"native_parent/{backend}/{parent}", "session", True)
    for column in ["original", "label"]:
        for mode in POLICIES:
            truth = test[column]
            neg = test[truth.isin(["LEAKAGE", "ARTIFACT"])]
            allowed = 1
            threshold = float(np.nextafter(np.sort(neg[mode])[::-1][allowed], np.inf))
            for budget, value in [
                ("exactly_one_allowed", threshold),
                ("10pct_allowance", capthreshold(neg[mode])),
            ]:
                oracles.append(
                    dict(
                        scope="Oracle Operating Point",
                        labels=column,
                        budget=budget,
                        policy=mode,
                        N=len(neg),
                        P=int((truth == "DISTINCT").sum()),
                        FP=int((neg[mode] >= value).sum()),
                        TP=int(((truth == "DISTINCT") & (test[mode] >= value)).sum()),
                    )
                )
    for partition, q in [("dev", dev), ("test", test)]:
        for stage in ["original", "label"]:
            for mode in POLICIES:
                n = q[q[stage] == "LEAKAGE"]
                for par, v in [("all", n), *n.groupby("parent")]:
                    bins.append(
                        dict(
                            split=partition,
                            label_version=stage,
                            policy=mode,
                            parent=par,
                            n=len(v),
                            n_exceed_frozen=int((v[mode] >= frozen[mode]).sum()),
                            median=v[mode].median(),
                            q90=v[mode].quantile(0.9),
                            maximum=v[mode].max(),
                        )
                    )
    natural = pd.read_csv(OUT / "meeting_cases.csv")
    old = f[f.dataset == "notsofar"].set_index("candidate")
    for mode in POLICIES:
        matched = natural.query("cohort=='historical95'").set_index("candidate")
        assert abs(matched[mode] - old.loc[matched.index, mode]).max() < 1e-6
    for name, q in natural.groupby("cohort"):
        assess(q, "notsofar/" + name, "session")
    independent = pd.read_csv(OUT / "known_meeting_mixtures.csv")
    assess(independent, "notsofar/constructed_known_fields", "session")
    for sid, q in independent.groupby("session"):
        q = q.copy()
        q["time_block"] = q.trial
        assess(q, "constructed_recording/" + sid, "time_block", True)
    for sid, q in natural.groupby("session"):
        q = q.copy()
        q["time_block"] = q.block // 15
        assess(q, "meeting/" + sid, "time_block", True)
    pd.DataFrame(summaries).to_csv(OUT / "operating_points.csv", index=False)
    pd.DataFrame(sessions).to_csv(OUT / "session_metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "paired_differences.csv", index=False)
    pd.DataFrame(oracles).to_csv(OUT / "oracle_operating_points.csv", index=False)
    pd.DataFrame(bins).to_csv(OUT / "negative_shift.csv", index=False)
    write(
        "calibration_resolution.json",
        dict(
            old_dev_n=7,
            old_test_n=15,
            probability_of_at_least_three_test_exceedances_if_exchangeable=comb(15, 3) / comb(22, 3),
            iid_min_zero_error_negatives_for_upper10_at95=29,
            source_snapshot="043f35329",
            frozen_thresholds=frozen,
            expanded_dev_thresholds=calibrated,
            frozen_verifier_sha256=digest(PRE / "verifier.json"),
        ),
    )


if __name__ == "__main__":
    main()
