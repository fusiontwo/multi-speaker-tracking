"""Score the native directions of new saved weights in a fresh process on fixed development panels."""

import argparse
import json
from pathlib import Path
import sys

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_factorial import measure
from phase_pipeline_subset import make_bank
from phase_pipeline_train import independent_rooms
from phase_reference import public
from phase_room_continue import R, digest
from phase_scratch import functions


def run(states, out, batch_size):
    hp, graph, initial, rest, utils = ctx = public()
    pred = functions(ctx, "reference")[0]
    wave = R.make_fns(graph, rest, hp, utils)["wave"]
    feat = jax.jit(lambda x: utils.get_mag_phase_features(x, hparams=hp))
    panels = independent_rooms(wave)
    panels["array"] = make_bank()[0]["array"]
    arrays, metrics = {}, {}
    for panel, (audio, coords, labels, truth) in panels.items():
        x = feat(audio)
        mic = R.mpe_batch(coords).astype("f4")
        arrays[panel + "_labels"] = labels
        arrays[panel + "_reference"] = truth
        for name, (state, sha) in states.items():
            key = name + "_" + panel
            parts = [
                pred(
                    state,
                    x[i : i + batch_size],
                    mic[i : i + batch_size],
                    np.zeros((len(x[i : i + batch_size]), 1), "f4"),
                )
                for i in range(0, len(x), batch_size)
            ]
            logits = list(map(np.concatenate, zip(*parts, strict=True)))
            arrays[key + "_logits"] = logits[0]
            metrics.setdefault(name, dict(sha256=sha, panels={}))["panels"][panel] = (
                measure(logits, labels, truth)
            )
    out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(out / "native.npz", **arrays)
    (out / "scores.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", nargs=2, action="append", required=True)
    p.add_argument("--batch-size", type=int, choices=(16, 32), default=16)
    p.add_argument("--training-precision", action="store_true")
    a = p.parse_args()
    if a.training_precision:
        jax.config.update("jax_default_matmul_precision", "highest")
    initial = public()[2]
    inputs = {
        name: (R.tree_load(Path(path), initial), digest(Path(path)))
        for name, path in a.weights
    }
    run(inputs, a.out, a.batch_size)
