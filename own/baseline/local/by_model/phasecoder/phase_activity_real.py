"""Research-only Small + fixed spatial readout and independent activity detector."""

import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_room_continue import R, digest
from phase_scratch import PHYSICAL_SCALE
from phase_small_endpoint import locata, rsl
from phase_spatial_feature import inference
from phase_spatial_readout import fuse
import phase_activity_decoder


def predictor(model, hp, vad_python, detector):
    directions = inference(model, hp, readout=partial(fuse, scale=PHYSICAL_SCALE))

    def predict(windows, xyz):
        if (
            windows.ndim != 3
            or windows.shape[1:] != (4000, len(xyz))
            or xyz.shape[1] != 3
        ):
            raise ValueError(
                "Expected 16 kHz, 250 ms multichannel clips and channel-ordered XYZ in metres"
            )
        with tempfile.TemporaryDirectory() as td:
            wave = Path(td) / "channel.npy"
            result = Path(td) / "prob.npy"
            np.save(wave, windows[:, :, 0])
            subprocess.run(
                [
                    vad_python,
                    "-IB",
                    phase_activity_decoder.__file__,
                    "detect",
                    wave,
                    detector,
                    result,
                ],
                check=True,
            )
            emit = np.load(result) >= 0.5
        post = directions(windows, xyz)[:, :37]
        conditional = post / np.maximum(post.sum(1, keepdims=True), 1e-30)
        # Adapter for the existing argmax-based endpoint API. The last column
        # encodes the fixed detector's decision, not a calibrated confidence.
        none = np.where(emit, 0.0, 0.51)
        return np.column_stack((conditional * (1 - none[:, None]), none))

    return predict


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "vad_python", "detector", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    model, hp, _ = R.load_trained_model(a.checkpoint)
    pred = predictor(model, hp, a.vad_python, a.detector)
    sha = digest(a.checkpoint)
    locata(model, hp, sha, a.output, spatial_predict=pred)
    rsl(model, hp, "test", None, sha, a.output, spatial_predict=pred)
    from phase_recovery_score import rsl as score_rsl
    from phase_small_endpoint import replay

    with np.load(a.output / "small-test-classes.npz") as z:
        test = score_rsl(replay.ARCHIVE / "rsl", "test", z["classes"])
    R.write_json(
        a.output / "scores.json",
        dict(
            protocol="modified research decoder; local roster and activity contract",
            checkpoint=sha,
            detector=digest(a.detector),
            scale=PHYSICAL_SCALE,
            rsl_test=test,
            locata=json.loads((a.output / "small-locata.json").read_text()),
        ),
    )
