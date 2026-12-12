"""Fit speech-detection fusion on training rooms; score its frozen operating point."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def features(vad, none):
    probabilities = np.column_stack((vad, none)).astype("f8")
    return logit(np.clip(probabilities, 1e-6, 1 - 1e-6))


def probabilities(model, vad, none):
    x = (features(vad, none) - model["mean"]) / model["scale"]
    return expit(x @ model["weights"] + model["bias"])


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fit(train, operating, output, match_recall=False):
    receipts = [
        json.loads(p.with_suffix(".json").read_text()) for p in (train, operating)
    ]
    assert all(
        r["speech_split"] == "train-clean-100" and r["esc_folds"] == [1, 2, 3, 4]
        for r in receipts
    )
    a, b = receipts
    assert a["bank_sha256"] != b["bank_sha256"] and not set(
        a["speech_files"]
    ).intersection(b["speech_files"])
    assert a["checkpoint"] == b["checkpoint"] and a["detector"] == b["detector"]
    with np.load(train) as z:
        x = features(z["vad_p"], z["none_head"])
        y = z["supported"].astype("f8")
    mu, sd = x.mean(0), x.std(0)
    x = (x - mu) / sd

    def objective(beta):
        s = x @ beta[:-1] + beta[-1]
        residual = expit(s) - y
        return (
            np.logaddexp(0, s).sum() - s @ y + 0.5 * (beta[:-1] @ beta[:-1]),
            np.r_[x.T @ residual + beta[:-1], residual.sum()],
        )

    result = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    model = dict(
        method="L2 logistic regression, C=1",
        features=[
            "Silero max chunk speech",
            "azimuth no-source",
            "elevation no-source",
            "distance no-source",
        ],
        mean=mu.tolist(),
        scale=sd.tolist(),
        weights=result.x[:-1].tolist(),
        bias=float(result.x[-1]),
        checkpoint=a["checkpoint"],
        detector=a["detector"],
        fit_windows=len(y),
        fit_sha256=sha(train),
        operating_sha256=sha(operating),
    )
    with np.load(operating) as z:
        neg = z["kind"] == "distractor"
        baseline_count = int((z["vad_p"][neg] >= 0.5).sum())
        p = probabilities(model, z["vad_p"], z["none_head"])
        # Lowest threshold allowing no more false alarms than default Silero
        # on the held-back training rooms. Ties are excluded conservatively.
        s = np.sort(p[neg])[::-1]
        threshold = (
            float(np.nextafter(s[baseline_count], np.inf))
            if baseline_count < len(s)
            else 0.0
        )
        model.update(
            threshold=threshold,
            operating_windows=len(p),
            distractors=len(s),
            silero_false=int(baseline_count),
            fused_false=int((p[neg] >= threshold).sum()),
        )
        if match_recall:
            active = z["supported"]
            count = int((z["azimuth"][active].argmax(1) != 37).sum())
            # Highest threshold retaining at least the native encoder's
            # training-partition recall. No held-out ROC inputs enter this fit.
            threshold = float(np.sort(p[active])[::-1][count - 1]) if count else 1.0
            model.update(
                operating_active=int(active.sum()),
                native_detected=count,
                threshold=threshold,
                fused_false=int((p[neg] >= threshold).sum()),
                operating_rule="native_recall",
                fused_detected=int((p[active] >= threshold).sum()),
            )
    output.write_text(json.dumps(model, indent=2) + "\n")


def evaluate(model, archive, output):
    receipt = json.loads(archive.with_suffix(".json").read_text())
    assert (
        model["checkpoint"] == receipt["checkpoint"]
        and model["detector"] == receipt["detector"]
    )
    assert receipt["speech_split"] in ("test-clean", "dev-clean")
    with np.load(archive) as z:
        active = z["supported"]
        p = probabilities(model, z["vad_p"], z["none_head"])
        emit = p >= model["threshold"]
        err = z["fused_error"]
        result = dict(
            archive_sha256=sha(archive),
            recall=float(emit[active].mean()),
            precision=float(active[emit].mean()),
            all_active_acc10=float((emit[active] & (err[active] <= 10)).mean()),
            conditions={},
        )
        for kind in np.unique(z["kind"]):
            mask = z["kind"] == kind
            kept = mask & active & emit
            result["conditions"][str(kind)] = dict(
                n=int(mask.sum()),
                active=int((mask & active).sum()),
                emitted=int(emit[mask].sum()),
                false=int((mask & ~active & emit).sum()),
                all_active_hits=int((kept & (err <= 10)).sum()),
                mean_no_source_probability=float(1 - p[mask].mean()),
                conditional_mae=float(err[kept].mean()) if kept.any() else None,
            )
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for name, args in [
        ("fit", ["train", "operating", "output"]),
        ("evaluate", ["model", "archive", "output"]),
    ]:
        cmd = sub.add_parser(name)
        for a in args:
            cmd.add_argument(a, type=Path)
        if name == "fit":
            cmd.add_argument("--match-native-recall", action="store_true")
    a = p.parse_args()
    if a.mode == "fit":
        fit(a.train, a.operating, a.output, a.match_native_recall)
    else:
        evaluate(json.loads(a.model.read_text()), a.archive, a.output)
