"""Cross one immutable set of waveforms and features between training and scoring devices."""

import argparse
import json
from pathlib import Path
import sys

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_pipeline_train import independent_rooms
from phase_reference import public
from phase_room_continue import R, digest
from phase_scratch import functions


def run(directory, checkpoints, output, canonical_nyquist=False):
    jax.config.update("jax_default_matmul_precision", "highest")
    hp, graph, init, rest, utils = ctx = public()
    from phase_nyquist import canonical

    def prep(wave):
        x = utils.get_mag_phase_features(wave, hparams=hp)
        return canonical(x) if canonical_nyquist else x

    features = jax.jit(prep)
    forward = functions(ctx, "reference")[0]
    bank = independent_rooms(R.make_fns(graph, rest, hp, utils)["wave"])
    directory.mkdir(exist_ok=True, parents=True)
    weights = {p.stem: R.tree_load(p, init) for p in checkpoints}
    report = {
        "backend": jax.default_backend(),
        "weights": {p.stem: digest(p) for p in checkpoints},
        "rooms": {},
    }
    for key, (wav, xyz, y, truth) in bank.items():
        if not key.endswith("ch_clean"):
            continue
        path = directory / (key + ".npz")
        m = R.mpe_batch(xyz).astype("f4")
        local = np.asarray(features(wav))
        if output is None:
            np.savez(path, wave=wav, xyz=xyz, y=y, t=truth, m=m, x=local)
            continue
        with np.load(path) as z:
            for field, value in [("xyz", xyz), ("y", y), ("t", truth), ("m", m)]:
                np.testing.assert_array_equal(z[field], value)
            other_wave, other_x = z["wave"], z["x"]
            if canonical_nyquist:
                other_x = np.asarray(canonical(jax.device_put(other_x)))
        ref_stft = np.asarray(features(other_wave))
        c = xyz.shape[1]
        diff = np.abs(ref_stft[..., c:] - other_x[..., c:])
        flip = diff > np.pi
        endpoints = flip[:, :, [0, -1], :]
        room = dict(
            reference_file_sha=digest(path),
            wave_relative_rms=float(
                np.linalg.norm(wav - other_wave) / np.linalg.norm(wav)
            ),
            feature_wrap_crossings_same_wave=int(flip.sum()),
            dc_nyquist_crossings=int(endpoints.sum()),
            shared_wave_magnitude_max_abs_error=float(
                np.max(abs(ref_stft[..., :c] - other_x[..., :c]))
            ),
            checks={},
        )
        active = y[:, 0] != 37
        for name, w in weights.items():
            outputs = {}
            for mode, x in [
                ("local", local),
                ("shared_wave", ref_stft),
                ("shared_features", other_x),
            ]:
                logits = np.concatenate(
                    [
                        np.asarray(
                            forward(
                                w, x[i : i + 32], m[i : i + 32], np.zeros((32, 1), "f4")
                            )[0]
                        )
                        for i in range(0, len(x), 32)
                    ]
                )
                outputs[mode] = logits
            metrics = {}
            for mode, logits in outputs.items():
                forced = logits[:, :37].argmax(1)
                emit = logits.argmax(1) != 37
                err = abs((forced * 10 - 180 - truth[:, 0] + 180) % 360 - 180)
                metrics[mode] = dict(
                    active=int(active.sum()),
                    forced_hits=int((active & (err <= 10)).sum()),
                    emitted_hits=int((active & emit & (err <= 10)).sum()),
                    classes=logits.argmax(1).tolist(),
                    forced_classes=forced.tolist(),
                    logits_rms_from_local=float(
                        np.sqrt(np.mean((logits - outputs["local"]) ** 2))
                    ),
                )
            room["checks"][name] = metrics
        report["rooms"][key] = room
    if output is not None:
        output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shared_cpu_inputs", type=Path)
    p.add_argument("--weights", nargs="+", default=[], type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--canonical-nyquist", action="store_true")
    a = p.parse_args()
    if a.output is None and jax.default_backend() != "cpu":
        p.error("Create the common fixture on CPU")
    run(a.shared_cpu_inputs, a.weights, a.output, a.canonical_nyquist)
