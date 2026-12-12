"""Fit spherical-wave steering vectors on the predefined 3-D grid with unknown source spectrum."""

import itertools
import sys
from pathlib import Path
import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_pipeline_subset import make_bank
from phase_fixed_fit import RUN, R


def main():
    bank, _ = make_bank()
    waves, coords, labels, truth = bank["train"]
    grid = np.array(list(itertools.product(np.arange(-160, 121, 40), [-22.5, 22.5], [0.64, 1.71])))
    a, e = np.radians(grid[:, :2]).T
    positions = (
        grid[:, 2, None] * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]).T
    )
    f = np.fft.rfftfreq(512, 1 / 16000)
    useful = (f >= 300) & (f <= 6500)
    receipts = []
    for w, xyz, t in zip(waves, coords, truth):
        rr = np.linalg.norm(positions[:, None] - xyz[None], axis=-1)
        l, r = np.triu_indices(len(xyz), 1)
        delay = rr[:, r] - rr[:, l]
        model = np.exp(-2j * np.pi * f[useful][None, :, None] * delay[:, None, :] / 343)
        _, _, s = signal.stft(w.T, fs=16000, nperseg=512, noverlap=384, boundary=None, padded=False)
        s = s[:, useful]
        energy = np.sum(abs(s) ** 2, axis=(1, 2))
        measured = np.sum(s[r] * s[l].conj(), axis=-1).T
        # One unknown spectrum/gain per window. Only relative channel levels/phases enter either score.
        phase_score = np.real((measured[None] * model.conj()).sum(axis=(1, 2))) / np.sum(
            abs(measured)
        )
        obs = np.log(np.maximum(energy, 1e-20)) / 2
        obs -= obs.mean()
        expected = -np.log(rr)
        expected -= expected.mean(1, keepdims=True)
        level_error = np.mean((expected - obs) ** 2, axis=1)
        receipts.append(
            dict(
                truth=t.tolist(),
                phase=grid[phase_score.argmax()].tolist(),
                amplitude=grid[level_error.argmin()].tolist(),
            )
        )
    report = {}
    for k in ("phase", "amplitude"):
        diff = abs(np.array([x[k] for x in receipts]) - truth)
        report[k] = dict(
            azimuth_hits=int(np.sum(diff[:, 0] <= 10)),
            elevation_hits=int(np.sum(diff[:, 1] < 1e-5)),
            distance_hits=int(np.sum(diff[:, 2] < 1e-5)),
        )
    RUN.mkdir(parents=True, exist_ok=True)
    R.write_json(
        RUN / "range-control.json",
        dict(n=64, grid=grid.tolist(), unknown_absolute_gain=True, summary=report, rows=receipts),
    )
    print(report)


if __name__ == "__main__":
    main()
