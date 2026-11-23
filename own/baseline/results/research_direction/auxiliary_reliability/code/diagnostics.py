from itertools import combinations
import numpy as np
import pandas as pd
from context import OUT, POLICIES, PRE, UNKNOWN, load
from auxlib import manifests
from statistics_eval import binomial, evaluate
from verify_aux import score_table


def main():
    primary = pd.read_csv(OUT / "candidate_scores.csv.gz")
    retained = primary.query("purged_keep and dataset=='libricss' and model=='directional'").copy()
    raw = manifests()
    splits = []
    sets = {}
    for span, (left, right) in {
        "model_and_prior_guard": (3.15, 1.15),
        "model_and_new_reference_guard": (3.15, 2.128),
    }.items():
        for s in ["train", "dev", "test"]:
            values = {}
            for row in retained[retained.split == s].itertuples():
                values[row.id] = {
                    u["source_utterance_id"]
                    for u in raw["libricss", row.session]["utterances"]
                    if u["start"] < row.block + right and u["end"] > row.block - left
                }
            sets[span, s] = values
        for a, b in combinations(["train", "dev", "test"], 2):
            overlap = set.union(set(), *sets[span, a].values()) & set.union(
                set(), *sets[span, b].values()
            )
            splits.append(
                dict(
                    guard=span,
                    split_a=a,
                    split_b=b,
                    shared_sources=len(overlap),
                    affected_a=sum(bool(v & overlap) for v in sets[span, a].values()),
                    affected_b=sum(bool(v & overlap) for v in sets[span, b].values()),
                )
            )
    pd.DataFrame(splits).to_csv(OUT / "context_overlap.csv", index=False)
    reference = load(OUT / "calibration_resolution.json")
    thresholds = reference["frozen_thresholds"]
    keys = sets["model_and_new_reference_guard", "test"]
    seen = set.union(
        set(),
        *sets["model_and_new_reference_guard", "train"].values(),
        *sets["model_and_new_reference_guard", "dev"].values(),
    )
    clean = retained[retained.id.isin([k for k, src in keys.items() if not src & seen])]
    data, _ = evaluate(clean, thresholds, "parent", "extended_context_purge")
    pd.DataFrame(data).to_csv(OUT / "context_sensitivity.csv", index=False)
    xt = pd.read_csv(OUT / "negative_controls.csv")
    mc = pd.read_csv(OUT / "mc_controls.csv")
    off = pd.read_csv(OUT / "offset_predictions.csv")
    test = retained[retained.split == "test"]
    strata = list(xt.groupby("kind")) + [
        ("MCA_all_source_silent", mc),
        ("MCA_context_artifact_whole", mc[mc.whole_artifact]),
        ("MCA_context_artifact_bins", mc[mc.material_bins > 0]),
        ("SpatialNet_offset_source_silent", off),
        ("SpatialNet_offset_context_artifact", off[off.whole_artifact]),
        ("real_proposal_leakage", test[test.label == "LEAKAGE"]),
    ]
    controls = []
    for kind, q in strata:
        for mode in POLICIES:
            accepted = int((q[mode] >= thresholds[mode]).sum())
            n = len(q)
            lo, hi = binomial(accepted, n)
            controls.append(
                dict(
                    category=kind,
                    policy=mode,
                    n=n,
                    meetings=q.session.nunique(),
                    accepted=accepted,
                    rejected=n - accepted,
                    vad_zero=int((q.vad_aux == 0).sum()),
                    accepted_vad_zero=int(((q.vad_aux == 0) & (q[mode] >= thresholds[mode])).sum()),
                    far_bin_lo=lo,
                    far_bin_hi=hi,
                )
            )
    pd.DataFrame(controls).to_csv(OUT / "control_rates.csv", index=False)
    weights = load(PRE / "verifier.json")
    zero = xt[xt.kind == "digital_silence"]
    _, pieces = score_table(zero, weights, "Acoustic + Spatial")
    rule = weights["models"]["Acoustic + Spatial"]
    feats = rule["columns"]
    pd.DataFrame(
        dict(
            feature=feats,
            median_logit_contribution=np.median(pieces, axis=0),
            median_input=zero[feats].median().to_numpy(),
            training_clip_low=rule["low"],
            training_clip_high=rule["high"],
        )
    ).sort_values("median_logit_contribution", ascending=False).to_csv(
        OUT / "silence_explanation.csv", index=False
    )
    v = pd.read_csv(OUT / "crossview_controls.csv")
    natural = pd.read_csv(OUT / "crossview_real.csv")
    meet = pd.read_csv(OUT / "meeting_cases.csv")
    c = v[(v.kind == "correct") & (v.tf_verdict != UNKNOWN) & (v.expected != UNKNOWN)]
    hits = int((c.tf_verdict == c.expected).sum())
    total = len(c)
    lo, hi = binomial(hits, total)
    wrong = int(((v.kind == "wrong_clock") & (v.tf_verdict != UNKNOWN)).sum())
    amb = int(((v.kind == "correct") & (v.expected == UNKNOWN) & (v.tf_verdict != UNKNOWN)).sum())
    g = meet.merge(natural, on=["session", "block", "cohort"], validate="one_to_one")
    historical = g[g.cohort == "historical95"].copy()
    historical["second_array_agrees_both_halves"] = (
        (historical.wearer >= 0)
        & (historical.wearer == historical.other_top_first)
        & (historical.wearer == historical.other_top_second)
    )
    historical.to_csv(OUT / "historical95_evidence.csv", index=False)
    from context import write

    write(
        "wearable_validation.json",
        dict(
            decisive_controls=total,
            correct=hits,
            accuracy_ci=[lo, hi],
            ambiguous_calls=amb,
            wrong_clock_calls=wrong,
            qualifies=bool(total >= 30 and lo >= 0.9 and wrong == 0),
            historical_unqualified_votes=historical.tf_verdict.value_counts().to_dict(),
            supporting_second_array=int(
                ((historical.label == "LEAKAGE") & historical.second_array_agrees_both_halves).sum()
            ),
        ),
    )
    # The sample simulation has genuine separate images; inventory it without using them to label real meetings.
    from context import BASE

    folder = BASE / "vendor/notsofar_challenge/sample_data/css_train_set"
    meta = load(next(folder.glob("*.json")))
    write(
        "simulation_reference_inventory.json",
        dict(
            source=str(folder),
            recordings=len(list(folder.glob("*.mixture"))),
            identifier=meta["index_value"],
            shapes={k: x["shape"] for k, x in meta["columns"].items() if "shape" in x},
            linked_real_meeting_ids=0,
            reason="Separate simulated CSS training recording; no shared real meeting or time axes.",
        ),
    )


if __name__ == "__main__":
    main()
