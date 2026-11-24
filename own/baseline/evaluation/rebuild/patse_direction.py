"""Measure oracle-target and blind dominant-direction extraction on registered development examples."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from baselines.patse.supervised_inference import load_supervised
from baselines.patse.model import phases_from_geometry
from evaluation.io import digest
from evaluation.metrics import si_sdr
from evaluation.spatial import gcc_phat


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "checkpoint", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    model, _ = load_supervised(a.checkpoint, "cpu")
    frequencies = torch.arange(model.win // 2 + 1) * model.sample_rate / model.win
    angles = np.deg2rad(np.arange(360))
    grid = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)
    rows = []
    for entry in json.loads(a.manifest.read_text())["examples"]:
        if entry["split"] != "dev":
            continue
        path = a.manifest.parent / entry["path"]
        if digest(path) != entry["sha256"]:
            raise ValueError(path)
        with np.load(path) as data:
            mix = data["mixture"]
            xy = data["microphones_m"]
            ref = data["reference"]
            speed = float(data["sound_speed_m_s"])
            sr = int(data["sample_rate"])
            lags = gcc_phat(
                mix.T,
                sr,
                max_lag_samples=int(
                    np.ceil(np.max(np.linalg.norm(xy[1:] - xy[0], axis=1)) * sr / speed)
                ),
            )
            delay = -(xy[1:] - xy[0]) @ grid.T / speed
            direction = grid[np.argmin(np.sum((delay - lags[:, None]) ** 2, axis=0))]
            scores = {}
            for arm, vector in [
                ("oracle_target", data["source_direction"]),
                ("blind_dominant", direction),
            ]:
                phase = phases_from_geometry(
                    torch.as_tensor(xy, dtype=torch.float32)[None],
                    torch.as_tensor(vector, dtype=torch.float32)[None],
                    frequencies,
                    speed,
                )
                with torch.inference_mode():
                    out = model(torch.as_tensor(mix, dtype=torch.float32)[None], phase)
                if isinstance(out, tuple):
                    out = out[0]
                signal = out.detach().reshape(-1).numpy()
                scores[arm] = si_sdr(ref, signal) - si_sdr(ref, mix[0])
            rows.append(
                dict(
                    id=entry["id"],
                    target_id=entry["target_id"],
                    scores=scores,
                    mixture_sha256=entry["sha256"],
                )
            )
    if not rows:
        raise ValueError("Empty registered development set")
    out = dict(
        scope="All available 4 s target windows of the historical two-speaker development room. Blind dominant DOA has no target enrollment; examples share a room and may overlap.",
        checkpoint_sha256=digest(a.checkpoint),
        manifest_sha256=digest(a.manifest),
        rows=rows,
        average_si_sdri_db={
            k: float(np.mean([r["scores"][k] for r in rows])) for k in rows[0]["scores"]
        },
    )
    with a.output.open("x") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
