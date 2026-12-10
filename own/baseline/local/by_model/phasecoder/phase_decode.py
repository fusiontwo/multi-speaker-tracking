"""Decode saved 38-class PhaseCoder posteriors with an externally supplied integer source count."""

import argparse
from pathlib import Path
import numpy as np


def decode(outputs, counts):
    outputs = np.asarray(outputs)
    counts = np.asarray(counts)
    if outputs.ndim != 2 or outputs.shape[1] != 38 or not np.isfinite(outputs).all():
        raise ValueError("Expected finite (frames, 38) azimuth scores in released class order")
    if (
        counts.shape != (len(outputs),)
        or not np.issubdtype(counts.dtype, np.integer)
        or np.any(counts < 0)
    ):
        raise ValueError("Expected one nonnegative integer source count per frame")
    grid = np.arange(-180, 180, 10)
    decoded = []
    for row, k in zip(outputs, counts, strict=True):
        spectrum = row[:36].astype(float, copy=True)
        spectrum[0] = max(spectrum[0], row[36])
        directions = []
        for _ in range(k):
            i = spectrum.argmax()
            if not np.isfinite(spectrum[i]):
                raise ValueError("Too many directions for 10-degree peak suppression")
            directions.append(int(grid[i]))
            spectrum[np.abs((grid - grid[i] + 180) % 360 - 180) <= 10] = -np.inf
        decoded.append(directions)
    return decoded


def presence_counts(probabilities):
    probabilities = np.asarray(probabilities)
    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != 38
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.allclose(probabilities.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("Expected normalized azimuth probabilities")
    return (probabilities[:, :37].sum(1) > probabilities[:, 37]).astype(int)


if __name__ == "__main__":
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("posterior", type=Path, help="NPZ with azimuth probabilities")
    p.add_argument("output", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--counts", type=Path, help="JSON list of external counts at matching 250 ms timestamps"
    )
    mode.add_argument(
        "--binary-presence",
        action="store_true",
        help="Equal-cost binary speech MAP, then a single direction",
    )
    a = p.parse_args()
    with np.load(a.posterior, allow_pickle=False) as z:
        scores = z["azimuth"]
        counts = json.loads(a.counts.read_text()) if a.counts else presence_counts(scores)
        result = decode(scores, counts)
    a.output.write_text(
        json.dumps(
            dict(
                frame_ms=250,
                conditioning="external source count" if a.counts else "model binary presence",
                directions_degrees=result,
            )
        )
        + "\n"
    )
