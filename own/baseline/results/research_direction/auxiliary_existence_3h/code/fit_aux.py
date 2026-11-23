"""Fit three small, fixed-regularization linear probes; choose each operating point only on development negatives."""

import argparse
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import numpy as np
from auxlib import CAP, MODES, OUT, SEED, digest, read, save
from verify_aux import FEATURE_SETS, score_table


def labeled_training():
    # Only the fit and calibration rows of the original directional proposal are accessed.
    anchors = pd.read_csv(OUT / "anchors.csv")
    anchors = anchors[
        (anchors.dataset == "libricss") & anchors.purged_keep & anchors.split.isin(["train", "dev"])
    ]
    labels = pd.read_csv(OUT / "labels.csv", usecols=["id", "label", "candidate", "model"])
    features = pd.read_csv(OUT / "features.csv")
    ids = set(anchors.candidate)
    d = features[(features.model == "directional") & features.candidate.isin(ids)].merge(
        labels[(labels.model == "directional") & labels.candidate.isin(ids)][["id", "label"]],
        on="id",
        validate="one_to_one",
    )
    return d[d.label != "UNVERIFIABLE"]


def cut_at_far(y, score, far):
    negatives = np.sort(np.asarray(score)[~np.asarray(y, dtype=bool)])[::-1]
    if not len(negatives):
        return None
    allowed = int(np.floor(far * len(negatives) + 1e-12))
    if allowed == len(negatives):
        return 0.0
    return float(np.nextafter(negatives[allowed], np.inf))


def fit():
    t = labeled_training()
    train = t[t.split == "train"]
    dev = t[t.split == "dev"]
    weights = {
        "models": {},
        "cohort_sha256": digest(OUT / "anchors.csv"),
        "feature_code": digest(Path(__file__).with_name("blind_features.py")),
        "label_code": digest(Path(__file__).with_name("witness.py")),
        "regularization_C": 0.25,
        "target_FAR": CAP,
        "scaling": "train 1st/99th percentile clipping, train mean/std; class-balanced L2 logistic regression",
        "data": {
            part: dict(
                n=len(v),
                distinct=int((v.label == "DISTINCT").sum()),
                negative=int((v.label != "DISTINCT").sum()),
            )
            for part, v in [("train", train), ("dev", dev)]
        },
    }
    trace = []
    for name, columns in FEATURE_SETS.items():
        x = train[columns].to_numpy()
        y = train.label.eq("DISTINCT")
        low, high = np.quantile(x, [0.01, 0.99], axis=0)
        scaler = StandardScaler().fit(np.clip(x, low, high))
        x = scaler.transform(np.clip(x, low, high))
        model = LogisticRegression(
            C=0.25, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=SEED
        ).fit(x, y)
        weights["models"][name] = dict(
            columns=columns,
            low=low.tolist(),
            high=high.tolist(),
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            coef=model.coef_[0].tolist(),
            bias=float(model.intercept_[0]),
        )
        v, _ = score_table(dev, weights, name)
        gold = dev.label.eq("DISTINCT").to_numpy()
        th = cut_at_far(gold, v, CAP)
        assert th is not None
        weights["models"][name]["threshold"] = th
        trace.append(
            dict(
                policy=name,
                threshold=th,
                dev_positives=int(gold.sum()),
                dev_negatives=int((~gold).sum()),
                dev_tp=int(((v >= th) & gold).sum()),
                dev_fp=int(((v >= th) & ~gold).sum()),
            )
        )
    save(OUT / "verifier.json", weights)
    pd.DataFrame(trace).to_csv(OUT / "calibration.csv", index=False)


def predict():
    w = read(OUT / "verifier.json")
    assert digest(Path(__file__).with_name("blind_features.py")) == w["feature_code"]
    d = pd.read_csv(OUT / "features.csv")
    index = [
        "id",
        "candidate",
        "dataset",
        "session",
        "block",
        "model",
        "split",
        "parent",
        "condition",
        "official",
        "purged_keep",
    ]
    rows = []
    for mode in MODES:
        q = d[index].copy()
        q["policy"] = mode
        if mode == "No Verification":
            q["score"] = 1.0
            q["decision"] = "ACCEPT"
            q["top_support"] = ""
            q["top_opposition"] = ""
            q["additional_feature_ms"] = 0.0
        else:
            v, c = score_table(d, w, mode)
            cols = np.array(w["models"][mode]["columns"])
            q["score"] = v
            q["decision"] = np.where(v >= w["models"][mode]["threshold"], "ACCEPT", "REJECT")
            q["top_support"] = cols[np.argmax(c, axis=1)]
            q["top_opposition"] = cols[np.argmin(c, axis=1)]
            q["additional_feature_ms"] = (
                d.acoustic_base_ms + d.embedding_ms if mode != "Spatial-only" else 0
            ) + (d.spatial_ms if mode != "Acoustic-only" else 0)
        rows.append(q)
    f = OUT / "predictions.csv"
    pd.concat(rows, ignore_index=True).to_csv(f, index=False)
    save(
        OUT / "prediction_seal.json",
        dict(
            weights=digest(OUT / "verifier.json"),
            features=digest(OUT / "features.csv"),
            predictions=digest(f),
            inputs="Only microphone and output-waveform features are scored. All policy/label joins occur during evaluation.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "predict"])
    stage = p.parse_args().stage
    (fit if stage == "fit" else predict)()
