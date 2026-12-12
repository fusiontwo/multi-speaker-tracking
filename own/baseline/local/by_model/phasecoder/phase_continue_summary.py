"""Collect the published Small milestone tables from actual optimizer and scoring receipts."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def run(root, baseline, output):
    gpu = read(output / "held-gpu/scores.json")
    prior = read(baseline / "verified-scratch-gpu/scores.json")
    curve = []
    for n, f, tag, det, side in (
        (2560, baseline / "scratch", "scratch2560", "detection-2048-2560", "noisy"),
        (5000, root / "scratch", "step5000", "detection-5000-10000", "clean"),
        (10000, root / "scratch", "step10000", "detection-5000-10000", "noisy"),
        (25000, root / "crossed", "step25000", "detection-25000-50000", "clean"),
        (50000, root / "crossed", "step50000", "detection-25000-50000", "noisy"),
    ):
        receipt = read(f / f"step-{n}.json")
        panel = (prior if n == 2560 else gpu)[tag]["panels"]
        ladder_path = (
            baseline / "scratch-ladder/scores.json"
            if n == 2560
            else output / f"ladder-{n}/scores.json"
        )
        ladder = read(ladder_path)["scores"][tag]
        held = [v for k, v in panel.items() if k.endswith("ch_clean")]
        logged = [v for k, v in receipt["panels"].items() if k.endswith("ch_clean")]
        assert [r["hits"] for r in logged] == [p["hits"] for p in held]
        det_score = read(output / (det + ".json"))["measurements"][side]["noise"]
        nval = sum(v["active"] + v["negative"] for v in held)
        hist = np.sum([p["native_histogram"] for p in held], axis=0)
        e_file = output / f"exposure-{n}.json"
        curve.append(
            dict(
                step=n,
                train_loss=receipt["loss"],
                lr=receipt["lr"],
                gradient_norm=receipt.get("gradient_norm"),
                parameter_update_norm=receipt.get("parameter_update_norm"),
                sample_exposure=receipt["sample_exposure"],
                presented_source_rirs=read(e_file)["presented_rirs"]
                if e_file.exists()
                else read(baseline / "exposure.json")["training"]["scratch"][
                    "source_rirs"
                ],
                elapsed_session_s=receipt["training_session_s"],
                room_active=sum(v["active"] for v in held),
                room_forced_hits=sum(v["hits"] for v in held),
                room_emitted_hits=sum(round(v["all_active_hits"] * v["active"]) for v in held),
                array_hits=panel["array"]["hits"],
                array_active=panel["array"]["active"],
                room_ce=sum(
                    (v["active"] + v["negative"]) * v["total_loss"] for v in held
                )
                / nval,
                room_histogram=hist.tolist(),
                room_direction_entropy_nats=(
                    sum(v["direction_entropy_nats"] * v["active"] for v in logged)
                    / sum(v["active"] for v in logged)
                    if all("direction_entropy_nats" in v for v in logged)
                    else None
                ),
                room_speech_coverage=sum(v["coverage"] * v["active"] for v in held)
                / sum(v["active"] for v in held),
                ladder_hits={
                    k: ladder[k]["native_hits"]
                    for k in ("direct", "early", "full", "mixed")
                },
                ladder_n=ladder["full"]["n"],
                noise_fpr=det_score["fpr"],
                noise_n=det_score["n"],
            )
        )
    actual = {}
    for n in (5000, 10000, 25000, 50000):
        j = read(output / f"real-{n}/endpoint.json")["splits"]
        row = {
            k: [j[k]["gi_known_count_250ms"][a] for a in ("macro_mae", "macro_acc10")]
            for k in ("dev", "test")
        }
        row["locata"] = j["locata"]["equal_split_macro"]
        actual[n] = row
    (output / "milestones.json").write_text(
        json.dumps(dict(curve=curve, real_local_macro=actual), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
