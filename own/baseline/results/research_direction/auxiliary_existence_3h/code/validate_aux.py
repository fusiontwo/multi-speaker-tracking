"""Independently recount the archived decisions, score raw PCM and fingerprint the actual inputs."""

from importlib.metadata import version
import json
import platform
import subprocess

import numpy as np
import pandas as pd

from auxlib import BASE, MANIFEST, MCA, MODES, OUT, ROOT, SPATIAL, STEMS, digest, read, save, stable
from blind_features import A, S, BIN, CONF, MODEL
from stream_io import beam_pair, raw_block
from verify_aux import predict


def ranking(values, positive, target):
    positives = values[positive]
    negatives = values[~positive]
    pairwise = positives[:, None] - negatives
    auc = np.mean((pairwise > 0) + 0.5 * (pairwise == 0))
    tp = fp = 0
    ap = 0.0
    best = 0
    budget = int(np.floor(len(negatives) * target))
    for score in np.unique(values)[::-1]:
        same = values == score
        new_tp = np.count_nonzero(same & positive)
        tp += new_tp
        fp += np.count_nonzero(same & ~positive)
        ap += new_tp / len(positives) * tp / (tp + fp)
        if fp <= budget:
            best = max(best, tp)
    return auc, ap, best


def check_numbers(features, labels, predictions):
    assert features.id.is_unique and labels.id.is_unique
    assert set(features.id) == set(labels.id)
    assert set(predictions.policy) == set(MODES)
    assert not predictions.duplicated(["id", "policy"]).any()
    assert all(set(part.id) == set(labels.id) for _, part in predictions.groupby("policy"))
    assert np.isfinite(features[A + S]).all().all()
    assert set(A + S).isdisjoint(labels.columns)
    reported = read(OUT / "metrics.json")["groups"]
    merged = predictions.merge(labels[["id", "label"]], on="id", validate="many_to_one")
    for group, report in reported.items():
        split, model, population = group.split("/")
        part = merged[(merged.split == split) & (merged.model == model)]
        if population == "source_purged":
            part = part[part.purged_keep]
        for policy, entry in report.items():
            cases = part[part.policy == policy]
            known = cases[cases.label != "UNVERIFIABLE"]
            accepted = known.decision.eq("ACCEPT").to_numpy()
            positive = known.label.eq("DISTINCT").to_numpy()
            assert len(cases) == entry["rows"]
            for category, mask in [
                ("TP", positive & accepted),
                ("FP", ~positive & accepted),
                ("TN", ~positive & ~accepted),
                ("FN", positive & ~accepted),
            ]:
                assert np.count_nonzero(mask) == entry[category]
            for cap in [0.05, 0.10, 0.20]:
                auc, ap, best = ranking(known.score.to_numpy(), positive, cap)
                assert np.allclose([auc, ap], [entry["AUROC"], entry["AUPRC"]], atol=1e-12)
                key = "recall_at_far" + str(round(cap * 100))
                if policy == "No Verification":
                    assert entry[key] is None and accepted.all()
                else:
                    assert np.isclose(best / sum(positive), entry[key])
    return len(reported) * len(MODES)


def live_checks(predictions, labels):
    recordings = read(OUT / "recordings.json")
    weights = read(OUT / "verifier.json")
    candidates = labels[
        (labels.model == "directional") & labels.purged_keep & labels.split.isin(["test", "transfer"])
    ]
    candidates = candidates.assign(order=candidates.candidate.map(stable)).sort_values("order")
    records = []
    for _, group in candidates.groupby(["split", "label"]):
        for case in group.head(3).itertuples(index=False):
            microphones = raw_block(recordings[case.session], case.block)
            streams, _ = beam_pair(microphones)
            output = predict(microphones, streams, weights)["policies"]
            saved = predictions[predictions.id == case.id].set_index("policy")
            for policy, value in output.items():
                err = abs(value["score"] - saved.at[policy, "score"])
                assert err < 1e-6 and value["decision"] == saved.at[policy, "decision"], (
                    case.id,
                    policy,
                    err,
                )
                records.append({"id": case.id, "policy": policy, "score_abs_error": err})
    return records


def accelerator_environment():
    query = (
        "import json, torch; "
        "print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda, "
        "cudnn=torch.backends.cudnn.version(), device=torch.cuda.get_device_name(0))))"
    )
    output = subprocess.check_output([str(BASE / ".venv-gpu/bin/python"), "-c", query], text=True)
    return json.loads(output)


def main():
    features = pd.read_csv(OUT / "features.csv")
    labels = pd.read_csv(OUT / "labels.csv")
    predictions = pd.read_csv(OUT / "predictions.csv")
    for column in ["primary_source_share", "aux_source_share"]:
        assert labels[column].dropna().between(0, 1.000001).all()
    assert len(features) == 2551 and len(predictions) == 10204
    seal = read(OUT / "prediction_seal.json")
    for key, filename in [
        ("weights", "verifier.json"),
        ("features", "features.csv"),
        ("predictions", "predictions.csv"),
    ]:
        assert digest(OUT / filename) == seal[key]
    for name, expected in read(OUT / "protocol.json")["files"].items():
        assert digest(ROOT / "code" / name) == expected
    inputs = read(OUT / "design.json")["inputs"]
    for key, path in [
        ("SpatialNet", SPATIAL),
        ("MCA_local", MCA),
        ("manifest_sha", MANIFEST),
        ("mapping_sha", STEMS),
    ]:
        assert digest(path) == inputs[key]
    historical = labels[
        (labels.model == "directional") & (labels.dataset == "libricss") & (labels.official == "test")
    ]
    assert len(historical) == 1656 and historical.legacy_distinct.sum() == 809
    assert set(labels.query("dataset == 'notsofar'").label) == {"UNVERIFIABLE"}
    groups = check_numbers(features, labels, predictions)
    checks = live_checks(predictions, labels)
    dependencies = [
        MODEL / name for name in ["final.raw", "mean.vec", "transform.mat", "extract.config"]
    ]
    dependencies += [
        CONF,
        BIN / "compute-mfcc-feats",
        BIN / "nnet3-copy",
        BIN / "nnet3-xvector-compute",
        BIN / "apply-cmvn-sliding",
    ]
    save(
        OUT / "validation.json",
        dict(
            feature_rows=len(features),
            labels=len(labels),
            predictions=len(predictions),
            unique_four_policy_comparisons=groups,
            actual_raw_to_score=checks,
            max_live_score_error=max(x["score_abs_error"] for x in checks),
            feature_weight_and_tool_sha256={str(p): digest(p) for p in dependencies},
            python=platform.python_version(),
            cpu=platform.machine(),
            accelerator=accelerator_environment(),
            packages={
                p: version(p)
                for p in [
                    "numpy",
                    "pandas",
                    "scipy",
                    "scikit-learn",
                    "kaldiio",
                    "soundfile",
                    "matplotlib",
                ]
            },
        ),
    )


if __name__ == "__main__":
    main()
