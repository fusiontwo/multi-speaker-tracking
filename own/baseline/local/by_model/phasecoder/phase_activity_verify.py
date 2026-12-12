"""Reconstruct real-window detection and single-dominant-source metrics from saved references."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_activity_decoder import activity_worker
from phase_activity_real import predictor
from phase_real_system import recordings, report
from phase_reference import OUT, R
from phase_room_continue import digest
from phase_short_speech import SpeechClassifier


def verify(
    folder,
    checkpoint,
    python,
    detector,
    calibration,
    speech_classifier=None,
    operating_point=None,
    direction_mask=None,
):
    model, hp, _ = R.load_trained_model(checkpoint)
    cfg = json.loads(calibration.read_text()) if calibration else None
    original = json.loads((folder / "scores.json").read_text())
    assert original["checkpoint"] == digest(checkpoint) and original[
        "detector"
    ] == digest(detector)
    assert original.get("calibration_sha256") == (
        digest(calibration) if calibration else None
    )
    assert original.get("direction_mask_sha256") == (
        digest(direction_mask) if direction_mask else None
    )
    classes = []
    assert original.get("speech_classifier_sha256") == (
        digest(speech_classifier) if speech_classifier else None
    )
    assert original.get("operating_point_sha256") == (
        digest(operating_point) if operating_point else None
    )
    acoustic = (
        SpeechClassifier(speech_classifier, operating_point)
        if speech_classifier
        else None
    )
    with activity_worker(python, detector) as detect:
        predict = predictor(
            model, hp, python, detector, cfg, detect, acoustic, direction_mask
        )
        for wave, xyz, *_ in recordings("locata"):
            z = predict(wave, xyz)
            classes.append(np.stack((z[:, :37].argmax(1), z.argmax(1)), axis=1))
    locata = np.concatenate(classes).astype("u1")
    np.savez_compressed(folder / "verified-locata-classes.npz", classes=locata)
    with np.load(folder / "small-test-classes.npz") as z:
        test = z["classes"]
        assert str(z["checkpoint_sha256"]) == digest(checkpoint)
    summary = {}
    for split, classes in [("locata", locata), ("test", test)]:
        with np.load(OUT / f"system-{split}.npz") as ref:
            truth = {k: ref[k] for k in ("truth", "valid", "rec", "group", "quiet")}
        assert classes.shape == (len(truth["rec"]), 2)
        metric = report(
            truth, (classes[:, 1] != 37).astype(int), classes[:, :1].astype(int) - 18
        )
        metric.update(
            recall=metric["emitted"] / metric["active"],
            quiet_fpr=metric["false_active"] / metric["quiet"],
            active_acc10=metric["any_hits"] / metric["active"],
        )
        summary[split] = metric
    first = original["locata"]
    current = summary["locata"]
    np.testing.assert_allclose(
        [
            current["recall"] * 100,
            current["active_acc10"] * 100,
            current["conditional_matched_mae"],
            current["false_active"],
        ],
        [
            first["native_coverage"],
            first["native_all_acc10"],
            first["native_conditional"][0],
            first["native_false_active_quiet"],
        ],
    )
    (folder / "verified-detection.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["folder", "checkpoint", "vad_python", "detector"]:
        p.add_argument(name, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--calibration", type=Path)
    mode.add_argument("--speech-classifier", type=Path)
    p.add_argument("--speech-operating-point", type=Path)
    p.add_argument("--direction-mask", type=Path)
    a = p.parse_args()
    verify(
        a.folder,
        a.checkpoint,
        a.vad_python,
        a.detector,
        a.calibration,
        a.speech_classifier,
        a.speech_operating_point,
        a.direction_mask,
    )
