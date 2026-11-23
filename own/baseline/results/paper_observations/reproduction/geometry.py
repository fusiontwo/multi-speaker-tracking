"""Move the interferer only, and query the frozen target extractor with the rendering DOA."""

import hashlib
from pathlib import Path
import gpuRIR
import numpy as np
import pandas as pd
from scipy.signal import oaconvolve
import soundfile as sf
import torch
from common import BASE, OLD, read, save, sha
from baselines.patse.supervised_inference import load_supervised
from evaluation.metrics import si_sdr
from experiments.four_patse_transfer import extraction


def main():
    p = read(OLD / "bearing_plan.json")
    selected = read(BASE / "results/metrics/four_model_validation/patse/selected.json")
    assert sha(selected["weight"]) == p["weight"]
    for f, checksum in p["sources"].items():
        assert sha(f) == checksum
    torch.set_num_threads(2)
    model, _ = load_supervised(Path(selected["weight"]), "cuda")
    rows = []
    for i, s in enumerate(p["scenes"]):
        center = np.array(s["centre"])
        mics = center + np.array([[0.025, 0, 0], [0, 0.025, 0], [-0.025, 0, 0], [0, -0.025, 0]])
        dry = [sf.read(f, frames=64000, dtype="float32")[0] for f in s["files"]]
        noise = np.random.default_rng(s["noise_seed"]).normal(size=(4, 64000))
        for a in [0, 15, 30, 45, 60, 90, 120, 180]:
            az = s["bearing_rad"] + np.deg2rad([0, a])
            targets = center + 1.2 * np.column_stack([np.cos(az), np.sin(az), np.zeros(2)])
            tm = gpuRIR.att2t_SabineEstimator(40, s["rt60"])
            room = s["room"]
            rir = gpuRIR.simulateRIR(
                room,
                gpuRIR.beta_SabineEstimation(room, s["rt60"]),
                targets,
                mics,
                gpuRIR.t2n(tm, room),
                tm,
                16000,
            )
            im = np.stack([oaconvolve(v[None, :], h, axes=1)[:, :64000] for v, h in zip(dry, rir)])
            im /= np.sqrt(np.mean(im[:, 0, :] ** 2, axis=-1))[:, None, None]
            x = im.sum(0)
            x += noise * np.std(x[0]) / np.std(noise[0]) * 10 ** (-15 / 20)
            gain = 0.8 / np.abs(x).max()
            out = extraction(model, (gain * x).astype("float32"), mics, targets)
            for j, y in enumerate(out):
                ss = [si_sdr(v * gain, y) for v in im[:, 0, :]]
                raw = si_sdr(im[j, 0] * gain, x[0] * gain)
                rows.append(
                    dict(
                        room=i,
                        source=j,
                        angle=a,
                        rt60=s["rt60"],
                        raw=raw,
                        si_sdr=ss[j],
                        gain=ss[j] - raw,
                        other_si_sdr=ss[1 - j],
                        target_wins=ss[j] > ss[1 - j],
                        rir_hash=hashlib.sha256(rir.tobytes()).hexdigest(),
                    )
                )
    d = pd.DataFrame(rows)
    save(d, "03_spatial_effectiveness/paired_bearings.csv")
    v = d.merge(
        pd.read_csv(OLD / "bearing_sweep.csv"), on=["room", "source", "angle"], suffixes=("", "_old")
    )
    assert len(v) == 48 and np.max(abs(v.gain - v.gain_old)) < 0.1, np.max(abs(v.gain - v.gain_old))


if __name__ == "__main__":
    main()
