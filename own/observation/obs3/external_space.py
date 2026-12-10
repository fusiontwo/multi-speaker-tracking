"""Apply the frozen two-source readouts to optical LOCATA directions at validated array-clock times."""

import argparse
import hashlib
import json
import numpy as np
from math import gcd
from scipy.signal import resample_poly
from scipy.optimize import linear_sum_assignment
import soundfile as sf
from language import RESULTS
from manifest import OWN
from spatial_transfer import Head
from phase import GRID
from spatial import peak_pair, write


def run(model):
    root = OWN / "baseline/.artifacts"
    base = root / "outputs/phase-locata-tracked"
    recordings = json.loads((base / "recordings.json").read_text())
    trace = base / "challenge-clock-all-source-angles.npz"
    with np.load(trace, allow_pickle=False) as data:
        head = None
        for i, r in enumerate(recordings):
            path = root / "data/locata" / r["source"]
            if not r["source"].startswith("eval/"):
                continue
            assert hashlib.sha256(path.read_bytes()).hexdigest() == r["input_sha256"]
            geom = np.array(r["tracked_geometry"]["local_coordinates_m"])
            if head is None:
                head = Head(model, geom)
                first = geom
            else:
                np.testing.assert_allclose(geom, first, atol=1e-6)
            audio, sr = sf.read(path, dtype="float32")
            audio = resample_poly(
                audio[:, r["channels"]], 16000 // gcd(sr, 16000), sr // gcd(sr, 16000), axis=0
            )
            active = data[f"source_activity_{i}"].astype(bool)
            ref = data[f"source_angles_{i}"]
            valid = data[f"tracker_ok_{i}"]
            for j in np.flatnonzero(valid & (active.sum(0) > 0) & (active.sum(0) <= 2)):
                truth = ref[active[:, j], j]
                clip = audio[j * 4000 : (j + 1) * 4000]
                assert len(clip) == 4000
                score = head(clip)
                az = GRID[peak_pair(score)[: len(truth)]]
                cost = abs((truth[:, None] - az[None, :] + 180) % 360 - 180)
                ix, jx = linear_sum_assignment(cost)
                hits = int((cost[ix, jx] <= 20).sum())
                yield dict(
                    recording=r["source"],
                    frame=int(j),
                    n=len(truth),
                    hits=hits,
                    truth=truth.tolist(),
                    az=az.tolist(),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["phase", "neural"])
    a = p.parse_args()
    write(RESULTS / f"locata-{a.model}.jsonl", run(a.model))
