"""Test azimuth equivariance of the independent Small using a fixed yaw group."""

import argparse
import json
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_pipeline_subset import make_bank
from phase_pipeline_train import independent_rooms
from phase_reference import public
from phase_room_continue import R, digest
from phase_scratch import functions


def rotate(xyz, degrees):
    centered = xyz - xyz.mean(1, keepdims=True)
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return centered @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def undo_yaw(prob, bins):
    # Both endpoint classes describe the same physical direction.
    merged = prob[:, :36].copy()
    merged[:, 0] += prob[:, 36]
    return np.column_stack((np.roll(merged, -bins, axis=1), prob[:, 37]))


def run(state, output):
    jax.config.update("jax_default_matmul_precision", "highest")
    hp, graph, initial, rest, utils = ctx = public()
    model = R.tree_load(state, initial)
    forward = functions(ctx, "reference")[0]
    feat = jax.jit(lambda w: utils.get_mag_phase_features(w, hparams=hp))
    bank = independent_rooms(R.make_fns(graph, rest, hp, utils)["wave"])
    bank["array"] = make_bank()[0]["array"]
    metrics, raw = {}, {}
    for panel, (wave, xyz, labels, truth) in bank.items():
        x = feat(wave)
        probs = []
        for k in range(36):
            pose = R.mpe_batch(rotate(xyz.astype("f8"), k * 10)).astype("f4")
            if not k:
                # Match the native geometry input exactly, including its original dtype.
                pose = R.mpe_batch(xyz).astype("f4")
            logits = np.concatenate(
                [
                    np.asarray(
                        forward(
                            model,
                            x[i : i + 32],
                            pose[i : i + 32],
                            np.zeros((32, 1), "f4"),
                        )[0]
                    )
                    for i in range(0, len(x), 32)
                ]
            )
            prob = softmax(logits.astype(float), axis=1)
            if not k:
                native = prob
            aligned = undo_yaw(prob, k)
            np.testing.assert_allclose(aligned.sum(1), 1, atol=1e-12)
            probs.append(aligned)
        averaged = np.mean(probs, axis=0)
        active = labels[:, 0] != 37
        raw.update(
            {
                panel + "_native": native,
                panel + "_averaged": averaged,
                panel + "_truth": truth,
                panel + "_active": active,
            }
        )
        metrics[panel] = {}
        for name, p in [("native", native), ("yaw_averaged", averaged)]:
            az = p[:, :-1].argmax(1) * 10 - 180
            emit = p.argmax(1) != p.shape[1] - 1
            err = np.abs((az - truth[:, 0] + 180) % 360 - 180)
            kept = active & emit
            metrics[panel][name] = dict(
                active=int(active.sum()),
                emitted=int(kept.sum()),
                forced_hits=int((active & (err <= 10)).sum()),
                emitted_hits=int((kept & (err <= 10)).sum()),
                forced_mae=float(err[active].mean()),
                conditional_mae=float(err[kept].mean()) if kept.any() else None,
                quiet=int((~active).sum()),
                false_active=int((~active & emit).sum()),
            )
    np.savez_compressed(output.with_suffix(".npz"), **raw)
    output.write_text(
        json.dumps(
            dict(
                backend=jax.default_backend(),
                checkpoint=digest(state),
                rotations=list(range(0, 360, 10)),
                panels=metrics,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.checkpoint, args.output)
