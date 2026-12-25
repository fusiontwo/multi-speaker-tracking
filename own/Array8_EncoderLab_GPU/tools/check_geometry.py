"""Offline MTSD audit. Ordinary time-domain cross-correlation, never an encoder input."""

import csv
import json
import numpy as np
from scipy.io import wavfile
from scipy.spatial.distance import cdist, pdist
from scipy.signal import butter, sosfilt
from tools.evaluate import reference
from tools.paths import DATA_DIR, ROOT
from preprocess.input_data import SESSIONS, geometry

OUT = ROOT / "logs/three_models/analysis"


def measure(meeting):
    base = DATA_DIR / "mtsd"
    info = json.loads((base / f"{meeting}_info.json").read_text())
    src = np.array(info["src_pos "])
    xyz = geometry(meeting).astype(float)
    xyz += [*info["linear array's center_pos"], 1.7]
    dist = cdist(src, xyz)
    # End-to-end arrival delay in samples, mic 8 minus mic 1.
    predicted = (dist[:, -1] - dist[:, 0]) * 16000 / 343
    rttm = base / f"{meeting}.rttm"
    names = list(dict.fromkeys(l.split()[7] for l in rttm.read_text().splitlines()))
    rate, audio = wavfile.read(base / f"{meeting}_array_2.wav", mmap=True)
    n = len(audio) // 3840
    ref = reference(rttm, 0, n * 24)
    labels = ref.argmax(0).reshape(n, 24)
    valid = (ref.sum(0).reshape(n, 24) == 1).all(1) & (labels == labels[:, :1]).all(1)
    rows = []
    band = butter(4, [750, 5300], btype="bandpass", fs=rate, output="sos")
    idx = np.flatnonzero(valid)
    # Sweep an end-to-end delay. Interpolate the ordinary correlation of
    # every microphone pair at its fractional share of the candidate delay.
    i, j = np.triu_indices(8, 1)
    grid = np.arange(-38, 38.01, 0.1)
    lag = grid[None, :] * (xyz[j, 1] - xyz[i, 1])[:, None] / np.ptp(xyz[:, 1])
    a = np.floor(lag).astype(int)
    b = lag - a
    scores = []
    for lo in range(0, len(idx), 32):
        x = audio[: n * 3840].reshape(n, 3840, 8)[idx[lo : lo + 32]].astype(float)
        x = sosfilt(band, x, axis=1)
        x = np.diff(x, axis=1)
        # FFT implements a linear correlation. Only lags up to 39 samples are needed.
        z = np.fft.rfft(x, 4096, axis=1)
        cc = np.fft.irfft(z[:, :, j] * z[:, :, i].conj(), axis=1)
        cc /= (
            np.linalg.norm(x[:, :, i], axis=1)[:, None, :]
            * np.linalg.norm(x[:, :, j], axis=1)[:, None, :]
            + 1e-10
        )
        ix = np.arange(len(i))[:, None]
        scores.append(((1 - b) * cc[:, a, ix] + b * cc[:, a + 1, ix]).mean(1))
    scores = np.vstack(scores)
    peaks = grid[scores.argmax(1)]
    for k, name in enumerate(names):
        mask = labels[idx, 0] == k
        sel = idx[mask]
        dominant = grid[scores[mask].mean(0).argmax()]
        first = grid[scores[mask][::2].mean(0).argmax()]
        second = grid[scores[mask][1::2].mean(0).argmax()]
        rows.append(
            [
                meeting,
                name,
                int(name == info["host_label"]),
                len(sel),
                round(dominant, 2),
                round(first, 2),
                round(second, 2),
                round(np.mean(abs(peaks[mask] - dominant) <= 1.5), 4),
            ]
        )
    print(
        meeting,
        "host",
        info["host_label"],
        "min distance",
        pdist(src).min(),
        "predicted",
        predicted.round(2),
        "min delay gap",
        pdist(predicted[:, None]).min(),
    )
    print("measured", [(r[1], r[4], r[7]) for r in rows])
    with (OUT / f"{meeting}_coordinates.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["position", "x", "y", "z", "mic8_minus_mic1_samples"])
        for k, loc in enumerate(src):
            w.writerow([k + 1, *loc, predicted[k]])
    with (OUT / f"{meeting}_delay.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chunk_zero_based", "speaker", "delay_samples", "peak_correlation"])
        w.writerows(
            zip(
                idx,
                [names[k] for k in labels[idx, 0]],
                peaks.round(2),
                scores.max(1).round(5),
            )
        )
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "geometry.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "session",
                "speaker",
                "host",
                "chunks",
                "delay_samples",
                "odd",
                "even",
                "within_1.5_samples",
            ]
        )
        for s in SESSIONS:
            w.writerows(measure(s))
