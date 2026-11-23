"""Recount frozen predictions, test ranks with independent implementations, and attest archived inputs."""

import hashlib
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import average_precision_score, roc_auc_score
import soundfile as sf

from context import BASE, FS, OUT, POLICIES, PRE, SPRINT, UNKNOWN, load, write
from auxlib import MANIFEST, STEMS, digest, manifests

SNAPSHOT = "043f35329e4f170d0470b0fea45a91d03869624e"


def frozen_inputs():
    original_weights = load(SPRINT / "environment_and_weights.json")["frozen_baselines"]
    expected = {BASE / x["path"]: x["sha256"] for x in original_weights}
    expected.update(
        {Path(p): h for p, h in load(PRE / "validation.json")["feature_weight_and_tool_sha256"].items()}
    )
    design = load(PRE / "design.json")["inputs"]
    expected.update({MANIFEST: design["manifest_sha"], STEMS: design["mapping_sha"]})
    hashes = {}
    for p, sha in expected.items():
        if p.is_dir():
            tree = hashlib.sha256()
            for f in sorted(q for q in p.rglob("*") if q.is_file()):
                tree.update(str(f.relative_to(p)).encode())
                with f.open("rb") as src:
                    for chunk in iter(lambda: src.read(1 << 20), b""):
                        tree.update(chunk)
            hashes[str(p)] = tree.hexdigest()
        else:
            hashes[str(p)] = digest(p)
        assert hashes[str(p)] == sha, p
    top = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    for name in [
        "features.csv",
        "labels.csv",
        "predictions.csv",
        "verifier.json",
        "recordings.json",
        "anchors.csv",
        "image_witness.csv",
    ]:
        p = PRE / name
        prior = subprocess.check_output(["git", "show", f"{SNAPSHOT}:{p.relative_to(top)}"])
        hashes[str(p)] = digest(p)
        assert hashlib.sha256(prior).hexdigest() == hashes[str(p)], p
    return hashes


def compare_metrics(group, aggregated):
    truth = group.label
    known = group[truth != UNKNOWN]
    positive = known.label.eq("DISTINCT")
    for _, row in aggregated.iterrows():
        mode = row.policy
        scores = known[mode]
        accept = scores >= row.threshold
        counts = [
            int((positive & accept).sum()),
            int((~positive & accept).sum()),
            int((~positive & ~accept).sum()),
            int((positive & ~accept).sum()),
        ]
        assert counts == [row.TP, row.FP, row.TN, row.FN], (row.scope, mode, counts)
        assert len(group) == row.n and len(known) == row.known
        if positive.nunique() == 2:
            assert np.isclose(roc_auc_score(positive, scores), row.AUROC, rtol=0, atol=1e-12)
            assert np.isclose(average_precision_score(positive, scores), row.AUPRC, rtol=0, atol=1e-12)
        else:
            assert np.isnan(row.AUROC) and np.isnan(row.AUPRC)


def main():
    hashes = frozen_inputs()
    scores = pd.read_csv(OUT / "candidate_scores.csv.gz", float_precision="round_trip")
    old = pd.read_csv(PRE / "predictions.csv", float_precision="round_trip")
    assert scores.id.is_unique and len(old) == 4 * len(scores)
    max_diff = 0.0
    for mode in POLICIES:
        original = old[old.policy == mode].set_index("id").loc[scores.id]
        max_diff = max(max_diff, float(np.abs(scores[mode] - original.score.to_numpy()).max()))
        assert np.array_equal(scores[mode + "_frozen"], original.decision.eq("ACCEPT"))
    assert max_diff < 1e-8
    assert old[old.policy == "No Verification"].decision.eq("ACCEPT").all()
    test = scores.query("dataset=='libricss' and model=='directional' and purged_keep and split=='test'")
    assert len(test) == 452 and test.id.is_unique
    assert (
        len(set(test.session) & set(scores.query("dataset=='libricss' and split=='dev'").session)) == 0
    )
    assert not test.query("change=='conflict'").label.ne(UNKNOWN).any()
    summaries = pd.read_csv(OUT / "operating_points.csv", float_precision="round_trip")
    physical = pd.read_csv(OUT / "session_metrics.csv", float_precision="round_trip")
    refs = pd.read_csv(OUT / "adjudication.csv")
    assert refs.id.is_unique and len(refs) == 1848
    portions = 0

    def check(group, rows):
        nonlocal portions
        compare_metrics(group, rows)
        portions += len(rows)

    check(test, summaries[summaries.scope == "libricss/test"])
    for sid, q in test.groupby("session"):
        check(q, physical[physical.scope == "recording/" + sid])
    boards = [
        ("meeting_cases", "cohort", "notsofar/", summaries),
        ("known_meeting_mixtures", None, "notsofar/constructed_known_fields", summaries),
        ("official_train_natural", None, "official_train/natural/all", None),
        ("official_train_constructed", None, "official_train/constructed/all", None),
    ]
    for path, col, namespace, table in boards:
        q = pd.read_csv(OUT / (path + ".csv"), float_precision="round_trip")
        if table is None:
            table = pd.read_csv(OUT / "official_train_metrics.csv", float_precision="round_trip")
        for name, g in q.groupby(col) if col else [("", q)]:
            check(g, table[table.scope == namespace + name])
    history = pd.read_csv(OUT / "historical95_evidence.csv")
    assert len(history) == 95 and history.candidate.is_unique
    assert not history[history["Acoustic + Spatial_accept"]].label.ne(UNKNOWN).any()
    assert len(history[history["Acoustic + Spatial_accept"]]) == 43
    assert history.loc[history.label == "LEAKAGE", "second_array_agrees_both_halves"].all()
    # Read the actual dry waveform with its pre/post guard; this check is independent of the control selector.
    control = pd.read_csv(OUT / "control_manifest.csv")
    recordings = load(PRE / "recordings.json")
    max_silent = 0.0
    for row in control[control.kind != "singleton"].itertuples():
        pre = int(FS * (0.35 if row.kind == "background" else 0.05))
        y, _ = sf.read(
            recordings[row.session]["stem"],
            start=row.block * FS - pre,
            stop=(row.block + 1) * FS + FS // 5,
            dtype="float32",
            always_2d=True,
        )
        max_silent = max(max_silent, float(abs(y).max()))
    assert max_silent <= 1 / 32768
    native = pd.read_csv(OUT / "mc_controls.csv")
    proof = pd.read_csv(OUT / "mc_context_evidence.csv").query("bin==-1").set_index(["session", "block"])
    native = native.set_index(["session", "block"]).loc[proof.index]
    is_art = (
        proof.same_slot
        & (proof.aux_dbfs >= -85)
        & (proof.minimum_gain >= 3)
        & (proof.minimum_residual >= 0.5)
    )
    assert np.array_equal(is_art, native.whole_artifact)
    w = pd.read_csv(OUT / "witness_controls.csv")
    typed = w.query(
        "kind=='known_contributions' and expected!='UNVERIFIABLE' and assigned!='UNVERIFIABLE'"
    )
    assert (typed.assigned == typed.expected).all() and w[w.kind == "wrong_clock"].assigned.eq(
        UNKNOWN
    ).all()
    evidence = test[test.label.eq("LEAKAGE") & test["Acoustic + Spatial_frozen"]]
    keep = [
        "id",
        "session",
        "parent",
        "block",
        "original",
        "label",
        "change",
        "ctf_label",
        "singleton_label",
        "image_witness",
        "vad_aux",
        "aux_power_share",
        "aux_reconstruction_db",
        "scm_similarity",
        "voice_cosine",
        *POLICIES,
    ]
    evidence[keep].to_csv(OUT / "false_acceptances.csv", index=False)
    ids = load(PRE / "design.json")["source_split"]["groups"]
    metadata = manifests()
    speakers = {}
    for split in ids:
        group = scores.query(
            "dataset=='libricss' and model=='directional' and purged_keep and split==@split"
        )
        names = {
            u["speaker"]
            for q in group.itertuples()
            for u in metadata["libricss", q.session]["utterances"]
            if u["start"] < q.block + 1.15 and u["end"] > q.block - 3.15
        }
        speakers[split] = names
    sampled = pd.read_csv(OUT / "runtime.csv")
    assert sampled.candidate.nunique() == 32 and len(sampled) == 96
    print("Independent recount and hashes verified.")
    write(
        "validation.json",
        dict(
            archived_commit=SNAPSHOT,
            frozen_input_sha256=hashes,
            original_prediction_rows=len(old),
            frozen_scores_checked=len(scores) * 3,
            score_max_abs=max_diff,
            metric_rows_recounted=portions,
            guarded_silence_max_abs=max_silent,
            field_control_verified=len(typed),
            field_control_binomial95_lower=float(beta.ppf(0.025, len(typed), 1)),
            speaker_id_train_test_overlap=len(speakers["train"] & speakers["test"]),
            speaker_id_dev_test_overlap=len(speakers["dev"] & speakers["test"]),
            verifier_cost_ms=sampled.groupby("policy")
            .milliseconds.agg(["median", lambda s: s.quantile(0.95)])
            .rename(columns={"<lambda_0>": "p95", "<lambda>": "p95"})
            .to_dict("index"),
            cpu=load(PRE / "validation.json")["cpu"],
            python=platform.python_version(),
        ),
    )


if __name__ == "__main__":
    main()
