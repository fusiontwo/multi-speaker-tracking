"""Compare measured and simulated acoustic scenes and cross-utterance spatial readouts."""

import argparse
import json
from pathlib import Path

import numpy as np


def profile(rows):
    result = {"windows": len(rows)}
    for col in (
        "rms",
        "spacing",
        "distance_m",
        "coherence",
        "ipd_cos",
        "rt60_s",
        "target_rt60_s",
        "drr_db",
        "gated_drr_db",
        "early_late_db",
    ):
        if col in rows[0]:
            values = np.array([r[col] for r in rows])
            result[col] = np.median(values, axis=0).tolist()
    return result


def centroids(x, label, fit, test):
    classes = np.unique(label[fit])
    centers = np.stack([x[fit & (label == value)].mean(axis=0) for value in classes])
    distance = np.square(x[test, None] - centers[None]).sum(axis=-1)
    return float(np.mean(classes[distance.argmin(axis=1)] == label[test]))


def regress_spacing(x, fit, test, spacing):
    # Intercept and scaling fit without access to the held-out rooms or voices.
    center, scale = x[fit].mean(axis=0), x[fit].std(axis=0)
    xx = (x - center) / np.maximum(scale, 1.0e-5)
    avg = spacing[fit].mean()
    train = xx[fit]
    beta = train.T @ np.linalg.solve(
        train @ train.T + np.eye(len(train)) * 4, spacing[fit] - avg
    )
    predicted = xx[test] @ beta + avg
    return {
        "mean_abs_m": float(abs(predicted - spacing[test]).mean()),
        "constant_mean_abs_m": float(abs(spacing[test] - avg).mean()),
    }


def representations(folder, rows):
    stage, room, voice, source = [
        np.array([r[k] for r in rows]) for k in ("stage", "room", "voice", "source")
    ]
    distance = np.array([np.median(r["spacing"]) for r in rows])
    rooms = np.unique(room)
    seen = np.isin(room, rooms[:16])
    seen_voice = np.isin(voice, [0, 1])
    result = {}
    with np.load(folder / "raw.npz") as data:
        for key in data.files:
            if not key.endswith("_spatial") and "_block" not in key:
                continue
            x = data[key].astype("f8")
            assert x.ndim == 2
            result[key] = {
                "utterance_across_rooms_4way": centroids(x, voice, seen, ~seen),
                "rir_stage_across_voice_room_5way": centroids(
                    x, stage, seen & seen_voice, ~seen & ~seen_voice
                ),
            }
            for s in np.unique(stage):
                mask = stage == s
                result[key][s] = {
                    "room_array_24way_across_source_and_voice": centroids(
                        x,
                        room,
                        mask & seen_voice & (source == 0),
                        mask & ~seen_voice & (source == 1),
                    ),
                    "median_spacing_regression": regress_spacing(
                        x,
                        mask & seen & seen_voice,
                        mask & ~seen & ~seen_voice,
                        distance,
                    ),
                }
    return result


def load_rows(folder):
    return [
        json.loads(line) for line in (folder / "scenes.jsonl").read_text().splitlines()
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = load_rows(args.root / "ladder")
    measured = load_rows(args.root / "measured")
    prior = json.loads(
        (args.root.parent / "phase-pipeline-20261211/distributions.json").read_text()
    )
    domains = {
        k: {
            field: v.get(field)
            for field in (
                "windows",
                "rms",
                "median_coherence",
                "median_ipd_cos",
                "median_spacing_percentiles",
                "distance_m",
            )
        }
        for k, v in prior.items()
    }
    for s in ("direct", "early", "full", "mixed", "scalar"):
        domains["ladder_" + s] = profile([r for r in rows if r["stage"] == s])
    domains["measured_dechorate"] = profile(measured)
    common = [r for r in rows if r["stage"] == "full" and r["voice"] == 0]
    rt60 = {
        k: float(np.mean([abs(r[k] - r["target_rt60_s"]) for r in common]))
        for k in ("rt60_s", "scalar_rt60_s")
    }
    result = dict(
        domains=domains,
        paired_48_responses_rt60_absolute_error_s=rt60,
        profile_note="Ladder full-response RT60/energy metadata describe each matched scene. Measured DRR uses a common gate.",
        identifiability="One array per simulated room and one utterance per voice. Each pair of labels is confounded.",
        reads=representations(
            args.root / "final-ladder", load_rows(args.root / "final-ladder")
        ),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
