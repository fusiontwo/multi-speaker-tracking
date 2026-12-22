"""Deny all input files except frozen model data and PCM-derived prediction caches at inference."""

import sys
from pathlib import Path
import numpy as np
from inference.replay import replay, RAW
import torch

ROOT = Path.cwd()
name = "ali_R8002_M8002"
with np.load(RAW / f"evidence_{name}.npz") as z:
    ref = {
        k: z[k]
        for k in (
            "prediction_full",
            "prediction_m5_13",
            "prediction_m6_13",
            "prediction_nemotron",
            "prediction_no_damage",
            "m5_13_a",
        )
    }
valid = {
    str((RAW / f"{part}_{name}.npz").resolve()) for part in ("ac", "array", "choices")
}
opened = set()


def guard(event, args):
    if event != "open" or isinstance(args[0], int):
        return
    path = Path(args[0]).resolve()
    if ROOT in path.parents:
        if str(path) in valid:
            opened.add(str(path))
            return
        if path.parent == ROOT / "checkpoints" and path.suffix == ".pt":
            return
        if path.suffix in (".py", ".pyc", ".so"):
            return
        raise AssertionError(str(path))
    if path.suffix in (
        ".rttm",
        ".json",
        ".jsonl",
        ".TextGrid",
        ".wav",
        ".flac",
        ".csv",
        ".npz",
    ):
        raise AssertionError(str(path))


sys.addaudithook(guard)
outputs, diag = replay(name)
assert opened == valid
for key, v in ref.items():
    if key.startswith("prediction_"):
        y = np.packbits(outputs[key[11:]], axis=2)
    else:
        y = diag[key]
    np.testing.assert_array_equal(v, y)
assert "no_damage_loss" in outputs
print("PASS: blind replay", name, len(ref), "matching arrays")
