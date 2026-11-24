"""Compare documented oracle bearing and blind dominant GCC-PHAT bearing on the three demos."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from evaluation.rebuild.spatex_cues import UPSTREAM, extract, load_model, wav
from evaluation.metrics import si_sdr
from evaluation.spatial import gcc_phat


def dominant_bearing(mix, xyz):
    # Direction points from the array toward the source, so near microphones lead.
    baseline = np.asarray(xyz)[1:] - xyz[0]
    limit = max(1, int(np.ceil(np.max(np.linalg.norm(baseline, axis=1)) * 8000 / 343)))
    measured = gcc_phat(mix, 8000, max_lag_samples=limit)
    grid = np.deg2rad(np.arange(360))
    directions = np.stack([np.sin(grid), np.cos(grid), np.zeros_like(grid)])
    predicted = -(baseline @ directions) / 343
    return int(np.argmin(np.sum((predicted - measured[:, None]) ** 2, axis=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    model = load_model(
        UPSTREAM / "configs/spatex_variable.json",
        UPSTREAM / "checkpoints/spatex_variable.pt",
        "cpu",
    )
    root = UPSTREAM / "docs/demo"
    rows = {}
    for scene in json.loads((root / "manifest.json").read_text())["scenes"]:
        folder = root / "audio" / scene["id"]
        xyz = np.asarray(scene["mic_xyz"], dtype="float32")
        n = scene["microphones"]
        mix = (
            np.stack(
                [wav(folder / f"mixture_mic{i + 1}.wav")[:, 0] for i in range(n)],
                axis=1,
            )
            / scene["playback_gain"]
        )
        estimated = dominant_bearing(mix, xyz[:n])
        ref = wav(folder / "reference_mic1.wav")[:, 0]
        scores = {}
        for key, bearing in [
            ("oracle_target", scene["azimuth"]),
            ("dominant_acoustic", estimated),
        ]:
            with torch.inference_mode():
                estimate = extract(
                    model,
                    torch.tensor(mix.T.copy())[None],
                    torch.tensor(xyz)[None],
                    bearing,
                )
            scores[key] = dict(
                bearing=bearing,
                si_sdri_db=si_sdr(ref, estimate[0, 0].cpu().numpy())
                - si_sdr(ref, mix[:, 0]),
            )
        rows[scene["id"]] = dict(channels=n, arms=scores)
    with a.output.open("x") as dest:
        json.dump(
            dict(
                rows=rows,
                selection="all released demos; dominant direction has no target enrollment",
            ),
            dest,
            indent=2,
        )


if __name__ == "__main__":
    main()
