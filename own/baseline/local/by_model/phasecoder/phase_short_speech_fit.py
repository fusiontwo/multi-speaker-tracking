"""Learn one research activity classifier and freeze its training-derived recall operating point."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import entr, softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_short_speech import SpeechClassifier


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path, split):
    m = json.loads(path.with_suffix(".json").read_text())
    assert m["features_sha"] == sha(path) and m["split"] == split
    with np.load(path) as z:
        return m, z["x"], z["y"], z["kind"], z["rms"]


def fit(paths, operating, native, target):
    from sklearn.ensemble import HistGradientBoostingClassifier

    op, ox, oy, ok, _ = load(operating, "train")
    assert op["aligned_sha"] == sha(native)
    with np.load(native) as z:
        np.testing.assert_array_equal(z["supported"], oy)
        count = int((z["azimuth"][oy].argmax(1) != 37).sum())
    batches = []
    for path in paths:
        m, x, y, k, levels = load(path, "train")
        assert m["vad_sha"] == op["vad_sha"] and m["esc_folds"] == op["esc_folds"] == [
            1,
            2,
            3,
            4,
        ]
        assert not set(m["files"]) & set(op["files"]) and not set(m["room_ids"]) & set(
            op["room_ids"]
        )
        usable = (k != "distractor") | (levels > 1e-8)
        batches.append((x[usable], y[usable]))
    x, y = map(np.concatenate, zip(*batches, strict=True))
    clf = HistGradientBoostingClassifier(
        max_iter=160,
        learning_rate=0.08,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=719,
    )
    clf.fit(x, y)
    p = clf.predict_proba(ox)[:, 1]
    threshold = float(np.sort(p[oy])[::-1][count - 1])
    trees = {f"tree_{i}": stage[0].nodes for i, stage in enumerate(clf._predictors)}
    np.savez_compressed(
        target,
        baseline=float(clf._baseline_prediction.ravel()[0]),
        threshold=threshold,
        trees=len(trees),
        vad_sha=op["vad_sha"],
        **trees,
    )
    portable = SpeechClassifier(target).score(ox)
    np.testing.assert_allclose(p, portable, rtol=1e-12, atol=1e-14)
    report = dict(
        model_sha256=sha(target),
        fit_archives={p.name: sha(p) for p in paths},
        operating_sha256=sha(operating),
        native_sha256=sha(native),
        fit_windows=len(x),
        fit_active=int(y.sum()),
        criterion="highest speech threshold matching native recall on held-back training rooms",
        operating_active=int(oy.sum()),
        native_detected=count,
        model_detected=int((p[oy] >= threshold).sum()),
        operating_distractors=int((ok == "distractor").sum()),
        false_distractors=int((p[ok == "distractor"] >= threshold).sum()),
        threshold=threshold,
        portable_max_abs_error=float(abs(p - portable).max()),
    )
    target.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


def match_fpr(model, operating, output):
    _, x, _, kind, _ = load(operating, "train")
    neg = kind == "distractor"
    count = int((x[neg, -1] >= 0.5).sum())
    detector = SpeechClassifier(model)
    scores = detector.score(x[neg])
    threshold = (
        float(np.nextafter(np.sort(scores)[::-1][count], np.inf))
        if count < len(scores)
        else 0.0
    )
    output.write_text(
        json.dumps(
            dict(
                model_sha256=sha(model),
                operating_sha256=sha(operating),
                criterion="match default Silero distractor false positives on held-back training rooms",
                threshold=threshold,
                windows=len(scores),
                default_false=count,
                classifier_false=int((scores >= threshold).sum()),
            ),
            indent=2,
        )
        + "\n"
    )


def score(model, path, archive, output, operating_point=None):
    cfg = json.loads(path.with_suffix(".json").read_text())
    assert cfg["split"] in ("dev", "test") and cfg["aligned_sha"] == sha(archive)
    _, x, y, k, _ = load(path, cfg["split"])
    detector = SpeechClassifier(model, operating_point)
    assert detector.vad_sha == cfg["vad_sha"]
    p = detector.score(x)
    emit = p >= detector.threshold
    with np.load(archive) as z:
        np.testing.assert_array_equal(z["supported"], y)
        err = z["fused_error"]
        force = err <= 10
        dist = entr(softmax(z["fused_azimuth"][:, :37], axis=1)).sum(1)
    conditions = {}
    for kind in np.unique(k):
        idx = k == kind
        kept = idx & emit & y
        conditions[str(kind)] = dict(
            n=int(idx.sum()),
            active=int((idx & y).sum()),
            emitted=int((idx & emit).sum()),
            false=int((idx & ~y & emit).sum()),
            hits=int((kept & force).sum()),
            forced_hits=int((idx & y & force).sum()),
            no_source=float(1 - p[idx].mean()),
            direction_entropy=float(dist[idx].mean()),
            conditional_mae=float(err[kept].mean()) if kept.any() else None,
        )
    output.write_text(
        json.dumps(
            dict(
                model_sha256=sha(model),
                prediction_sha256=sha(archive),
                threshold=detector.threshold,
                conditions=conditions,
                recall=float(emit[y].mean()),
                precision=float(y[emit].mean()),
                all_active_acc10=float((emit[y] & force[y]).mean()),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="mode", required=True)
    f = subs.add_parser("fit")
    for n in ("operating", "native", "target"):
        f.add_argument(n, type=Path)
    f.add_argument("train", type=Path, nargs="+")
    e = subs.add_parser("score")
    for n in ("model", "features", "archive", "output"):
        e.add_argument(n, type=Path)
    e.add_argument("--operating-point", type=Path)
    o = subs.add_parser("match-fpr")
    for n in ("model", "operating", "output"):
        o.add_argument(n, type=Path)
    a = p.parse_args()
    if a.mode == "fit":
        fit(a.train, a.operating, a.native, a.target)
    elif a.mode == "match-fpr":
        match_fpr(a.model, a.operating, a.output)
    else:
        score(a.model, a.features, a.archive, a.output, a.operating_point)
