"""Partial identification, missing-label selection, VAD-zero analysis and same-rule conservative dev calibration."""

import numpy as np
import pandas as pd
from context import OUT, POLICIES, UNKNOWN
from statistics_eval import evaluate


def bounds(group, mode, th):
    positive = group.label.eq("DISTINCT")
    unknown = group.label.eq(UNKNOWN)
    neg = ~(positive | unknown)
    a = group[mode] >= th
    tp = int((a & positive).sum())
    fp = int((a & neg).sum())
    ua = int((a & unknown).sum())
    ur = int((~a & unknown).sum())
    n = int(neg.sum())
    p = int(positive.sum())

    def ratio(x, y):
        return x / y if y else np.nan

    return dict(
        TP=tp,
        FP=fp,
        P=p,
        N=n,
        unknown_accepted=ua,
        unknown_rejected=ur,
        accepted=int(a.sum()),
        FAR_low=ratio(fp, n + ur),
        FAR_high=ratio(fp + ua, n + ua),
        precision_low=ratio(tp, int(a.sum())),
        precision_high=ratio(tp + ua, int(a.sum())),
        recall_low=ratio(tp, p + ur),
        recall_high=ratio(tp + ua, p + ua),
    )


def robust_cut(dev, mode):
    for th in sorted(np.r_[-np.inf, np.nextafter(dev[mode].unique(), np.inf)]):
        if bounds(dev, mode, th)["FAR_high"] <= 0.1:
            return th
    raise ValueError("No development negatives")


def main():
    from context import load

    f = pd.read_csv(OUT / "candidate_scores.csv.gz")
    t = f.query("model=='directional' and dataset=='libricss' and purged_keep")
    dev = t[t.split == "dev"]
    test = t[t.split == "test"]
    record = load(OUT / "calibration_resolution.json")
    frozen = record["frozen_thresholds"]
    cal = record["expanded_dev_thresholds"]
    # Restore bit-exact score values (the deployable boundary can be one ULP above a dev order statistic).
    from evaluate import all_scores

    raw, _ = all_scores()
    s = raw.set_index("id")
    dev = dev.copy()
    test = test.copy()
    for m in POLICIES:
        dev[m] = dev.id.map(s[m])
        test[m] = test.id.map(s[m])
    robust = {m: robust_cut(dev, m) for m in POLICIES}
    rows = []
    for rule, ths in [("frozen", frozen), ("expanded_dev", cal), ("worst_case_dev_sensitivity", robust)]:
        for split, q in [("dev", dev), ("test", test)]:
            for m in POLICIES:
                rows.append(
                    dict(rule=rule, split=split, policy=m, threshold=ths[m], **bounds(q, m, ths[m]))
                )
    pd.DataFrame(rows).to_csv(OUT / "missing_label_bounds.csv", index=False)
    a, p = evaluate(test, robust, "parent", "post_primary_conservative")
    pd.DataFrame(a).to_csv(OUT / "conservative_operating_point.csv", index=False)
    bias = []
    sets = {
        "originally_known": test.original != UNKNOWN,
        "newly_supported": test.change == "added",
        "expanded_known": test.label != UNKNOWN,
        "still_unknown": test.label == UNKNOWN,
    }
    for name, mask in sets.items():
        q = test[mask]
        row = dict(
            stratum=name,
            n=len(q),
            overlap_200ms=(q.annotated_overlap_s >= 0.2).mean(),
            zero_vad=(q.vad_aux == 0).mean(),
            combined_accept=(q["Acoustic + Spatial"] >= frozen["Acoustic + Spatial"]).mean(),
        )
        for column in [
            "vad_aux",
            "aux_rms_dbfs",
            "primary_rms_dbfs",
            "scm_similarity",
            "voice_cosine",
            "aux_reconstruction_db",
            "primary_reconstruction_db",
            "aux_power_share",
            "Acoustic + Spatial",
        ]:
            row[column + "_median"] = q[column].median()
        bias.append(row)
    pd.DataFrame(bias).to_csv(OUT / "verification_bias.csv", index=False)
    strata = []
    for variable, values in [
        ("overlap", np.where(test.annotated_overlap_s >= 0.2, "at_least_200ms", "shorter")),
        ("aux_vad", np.where(test.vad_aux == 0, "zero", "nonzero")),
        ("level_quartile", pd.qcut(test.aux_rms_dbfs, 4, labels=["Q1", "Q2", "Q3", "Q4"])),
        ("parent", test.parent),
        ("overlap_condition", test.condition),
    ]:
        for category, q in test.groupby(values, observed=True):
            strata.append(
                dict(
                    variable=variable,
                    category=category,
                    n=len(q),
                    old_known=(q.original != UNKNOWN).sum(),
                    current_known=(q.label != UNKNOWN).sum(),
                    distinct=(q.label == "DISTINCT").sum(),
                    leak=(q.label == "LEAKAGE").sum(),
                )
            )
    pd.DataFrame(strata).to_csv(OUT / "coverage_strata.csv", index=False)
    vad = []
    for cohort, g in [("libricss", test), *pd.read_csv(OUT / "meeting_cases.csv").groupby("cohort")]:
        for flag, q in g.groupby(g.vad_aux == 0):
            for lab, v in q.groupby("label"):
                for mode in POLICIES:
                    vad.append(
                        dict(
                            cohort=cohort,
                            vad_zero=flag,
                            label=lab,
                            policy=mode,
                            n=len(v),
                            accepted=int((v[mode] >= frozen[mode]).sum()),
                        )
                    )
    pd.DataFrame(vad).to_csv(OUT / "vad_decisions.csv", index=False)


if __name__ == "__main__":
    main()
