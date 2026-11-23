"""Describe transfer predictions without equating acceptance with a new speaker or scoring unknown labels."""

import pandas as pd
from auxlib import MODES, OUT, manifests, read, save
from blind_features import A, S


def splits():
    a = pd.read_csv(OUT / "anchors.csv").query("dataset=='libricss'")
    raw = manifests()
    sets = {}
    sessions = {}
    for partition in ["train", "dev", "test"]:
        g = a[(a.split == partition) & a.purged_keep]
        sources = set()
        speakers = set()
        for sid, w in g.groupby("session"):
            u = raw["libricss", sid]["utterances"]
            for b in w.block:
                for e in u:
                    if e["start"] < b + 1.15 and e["end"] > b - 3.15:
                        sources.add(e["source_utterance_id"])
                        speakers.add(e["speaker"])
        sets[partition] = sources, speakers
        sessions[partition] = set(g.session)
    records = []
    for i, j in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        records.append(
            dict(
                partition1=i,
                partition2=j,
                shared_recordings=len(sessions[i] & sessions[j]),
                shared_guarded_source_utterances=len(sets[i][0] & sets[j][0]),
                shared_speaker_identities=len(sets[i][1] & sets[j][1]),
            )
        )
    assert all(r["shared_recordings"] == r["shared_guarded_source_utterances"] == 0 for r in records)
    return records


def main():
    from scipy.stats import beta

    f = pd.read_csv(OUT / "features.csv")
    l = pd.read_csv(OUT / "labels.csv")
    p = pd.read_csv(OUT / "predictions.csv")
    s = f[f.dataset == "notsofar"].copy()
    g = s.merge(
        l[
            [
                "id",
                "label",
                "reference_kind",
                "reason",
                "primary_owner",
                "aux_owner",
                "annotated_overlap_s",
                "ct_primary_margin",
                "ct_aux_margin",
                "primary_unique",
                "aux_unique",
            ]
        ],
        on="id",
        validate="one_to_one",
    )
    for mode in MODES:
        key = {
            "No Verification": "all",
            "Acoustic-only": "acoustic",
            "Spatial-only": "spatial",
            "Acoustic + Spatial": "combined",
        }[mode]
        v = p[p.policy == mode].set_index("id")
        for col in ["score", "decision", "top_support", "top_opposition"]:
            g[key + "_" + col] = g.id.map(v[col])
    g["conflict"] = g.acoustic_decision != g.spatial_decision
    train = f[
        (f.dataset == "libricss") & (f.model == "directional") & (f.split == "train") & f.purged_keep
    ]
    lo = train[A + S].quantile(0.05)
    hi = train[A + S].quantile(0.95)
    g["features_outside_train_90pct"] = ((g[A + S] < lo) | (g[A + S] > hi)).sum(axis=1)
    g.to_csv(OUT / "notsofar_cases.csv", index=False)
    dev = f.merge(l[["id", "label"]], on="id").query(
        "split=='dev' and model=='directional' and purged_keep"
    )
    neg = dev[dev.label == "LEAKAGE"]
    ac = float(neg.voice_cosine.median())
    sp = float(neg.scm_similarity.median())
    cal = pd.read_csv(OUT / "calibration.csv")
    far_ci = []
    for r in cal.itertuples():
        k, n = r.dev_fp, r.dev_negatives
        far_ci.append(
            dict(
                policy=r.policy,
                fp=k,
                negatives=n,
                lower=0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)),
                upper=1 if k == n else float(beta.ppf(0.975, k + 1, n - k)),
            )
        )
    checks = pd.read_csv(OUT / "label_controls.csv")
    tests = []
    for (split, kind), v in checks.groupby(["split", "condition"]):
        labelled = v.observed != "UNVERIFIABLE"
        expected = v.expected != "UNVERIFIABLE"
        n = int((labelled & expected).sum())
        tests.append(
            dict(
                split=split,
                condition=kind,
                rows=len(v),
                confirmed=int(labelled.sum()),
                decisive_truth=int(expected.sum()),
                both_decisive=n,
                correct_when_both=int((labelled & expected & (v.observed == v.expected)).sum()),
                labelled_on_ambiguous=int((labelled & ~expected).sum()),
            )
        )
    numeric = {
        k: {"median": float(v.median()), "p95": float(v.quantile(0.95))}
        for k, v in pd.read_csv(OUT / "runtime.csv").groupby("policy").milliseconds
    }
    save(
        OUT / "diagnostics.json",
        dict(
            nearfield_witness_counts={
                name: {
                    key: int((l.loc[l.dataset == "notsofar", name + "_" + key] >= value).sum())
                    for key, value in {
                        "unique": 0.28,
                        "margin": 0.18,
                        "full": 0.28,
                        "source_share": 0.72,
                        "env": 0.40,
                        "env_margin": 0.10,
                        "lag_corr": 0.12,
                    }.items()
                }
                for name in ["primary", "aux"]
            },
            split_overlap=splits(),
            calibration_FAR_binomial_intervals=far_ci,
            incremental_service_ms=numeric,
            transfer=dict(
                n=len(g),
                meetings=g.session.nunique(),
                labels=g.label.value_counts().to_dict(),
                acoustic_accept=int((g.acoustic_decision == "ACCEPT").sum()),
                spatial_accept=int((g.spatial_decision == "ACCEPT").sum()),
                combined_accept=int((g.combined_decision == "ACCEPT").sum()),
                combined_reject=int((g.combined_decision == "REJECT").sum()),
                operating_breakdown={
                    action: dict(
                        total=len(v),
                        overlap_200ms=int((v.annotated_overlap_s >= 0.2).sum()),
                        zero_overlap=int((v.annotated_overlap_s == 0).sum()),
                        zero_vad=int((v.vad_aux == 0).sum()),
                        active_vad=int((v.vad_aux >= 0.6).sum()),
                    )
                    for action, v in g.groupby("combined_decision")
                },
                no_score=95 - len(g),
                disagreement=int(g.conflict.sum()),
                vad_at_least_60pct=int((g.vad_aux >= 0.60).sum()),
                acoustic_similarity_above_dev_leak_median=int((g.voice_cosine >= ac).sum()),
                dev_leak_cosine_median=ac,
                scm_similarity_above_dev_leak_median=int((g.scm_similarity >= sp).sum()),
                dev_leak_scm_median=sp,
                median_outside_decile_features=float(g.features_outside_train_90pct.median()),
            ),
            known_contribution_controls=tests,
            weight_and_source_hashes=read(OUT / "design.json")["inputs"],
        ),
    )


if __name__ == "__main__":
    main()
