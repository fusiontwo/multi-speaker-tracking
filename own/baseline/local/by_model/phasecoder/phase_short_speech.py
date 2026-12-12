"""Amplitude-normalized short-window speech features and portable boosted-tree inference."""

import functools
import hashlib
import json
import numpy as np
from scipy.special import expit


@functools.cache
def mel_filters():
    freqs = np.fft.rfftfreq(512, 1 / 16000)
    edges = 700 * np.expm1(np.linspace(np.log1p(70 / 700), np.log1p(7800 / 700), 34))
    up = (freqs[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    down = (edges[2:] - freqs[:, None]) / (edges[2:] - edges[1:-1])
    filters = np.maximum(0, np.minimum(up, down))
    return (filters / filters.sum(0)).astype("f4")


def spectral(waves):
    """32 mel bands, band dynamics and framewise harmonicity at plausible speech periods."""
    from scipy.fft import rfft, irfft

    results = []
    for i in range(0, len(waves), 64):
        wave = np.asarray(waves[i : i + 64], dtype="f4")
        wave = wave / np.maximum(np.sqrt((wave * wave).mean(1, keepdims=True)), 1e-8)
        frames = np.lib.stride_tricks.sliding_window_view(wave, 400, axis=1)[:, ::160]
        tapered = frames * np.hanning(400).astype("f4")
        power = abs(rfft(tapered, 512, axis=2)) ** 2
        mel = np.log1p(power @ mel_filters())
        # FFT zero-padding to at least 799 samples gives linear autocorrelation.
        corr = irfft(abs(rfft(tapered, 1024, axis=2)) ** 2, 1024, axis=2)
        ac = corr[:, :, 32:231] / np.maximum(corr[:, :, :1], 1e-7)
        harmonic = ac.max(2)
        pitch_lag = 32 + ac.argmax(2)
        results.append(
            np.column_stack(
                (
                    mel.mean(1),
                    mel.std(1),
                    abs(np.diff(mel, axis=1)).mean(1),
                    harmonic.mean(1),
                    harmonic.std(1),
                    np.median(pitch_lag, axis=1),
                    np.median(abs(np.diff(pitch_lag)), axis=1),
                )
            ).astype("f4")
        )
    return np.concatenate(results)


def features(waves, vad):
    return np.column_stack((spectral(waves), vad)).astype("f4")


class SpeechClassifier:
    def __init__(self, path, operating_point=None):
        with np.load(path, allow_pickle=False) as z:
            self.baseline = float(z["baseline"])
            self.threshold = float(z["threshold"])
            self.vad_sha = str(z["vad_sha"])
            self.trees = [z[f"tree_{i}"] for i in range(int(z["trees"]))]
        if operating_point:
            setting = json.loads(operating_point.read_text())
            with path.open("rb") as f:
                if (
                    setting["model_sha256"]
                    != hashlib.file_digest(f, "sha256").hexdigest()
                ):
                    raise ValueError(
                        "Operating point belongs to a different speech classifier"
                    )
            self.threshold = float(setting["threshold"])

    def score(self, x):
        raw = np.full(len(x), self.baseline)
        for tree in self.trees:
            ix = np.zeros(len(x), dtype="i4")
            while True:
                rows = np.flatnonzero(~tree["is_leaf"][ix].astype(bool))
                if not len(rows):
                    break
                node = tree[ix[rows]]
                left = x[rows, node["feature_idx"]] <= node["num_threshold"]
                ix[rows] = np.where(left, node["left"], node["right"])
            raw += tree["value"][ix]
        return expit(raw)
