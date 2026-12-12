"""Evaluate an independent speech detector with native Small direction posteriors."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

KINDS = ("clean", "mixed", "distractor", "silence")


def silero(windows, model):
    """One channel, independent 250 ms windows. Pad the last 32 ms chunk."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model), options, providers=["CPUExecutionProvider"]
    )
    scores = []
    for i in range(0, len(windows), 32):
        batch = np.pad(windows[i : i + 32], ((0, 0), (0, 96)))
        state = np.zeros((2, len(batch), 128), "f4")
        context = np.zeros((len(batch), 64), "f4")
        frames = []
        for chunk in np.split(batch, 8, axis=1):
            x = np.concatenate((context, chunk), axis=1)
            prob, state = session.run(
                None, {"input": x, "state": state, "sr": np.array(16000, dtype="int64")}
            )
            frames.append(prob[:, 0])
            context = chunk[:, -64:]
        scores.append(np.max(frames, axis=0))
    return np.concatenate(scores)


def evaluate(checkpoint, seed, vad_python, detector, out, fresh_rooms=None):
    import jax
    from scipy.special import softmax, entr

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase_reference import public
    from phase_room_continue import R, digest
    from phase_scratch import functions, PHYSICAL_SCALE
    from phase_spatial_feature import spectrum
    from phase_spatial_readout import fuse

    hp, graph, init, rest, utils = ctx = public()
    weights = R.tree_load(checkpoint, init)
    predict = functions(ctx, "reference")[0]
    render = R.make_fns(graph, rest, hp, utils)["wave"]
    features = jax.jit(lambda w: utils.get_mag_phase_features(w, hparams=hp))
    bank = R.Window()
    bank.keys = [0]
    bank_path = fresh_rooms or R.VALBANK
    bank.shards = {0: R.load_shard(bank_path)}
    bank.counts = [len(bank.shards[0]["room"])]
    files = R.val_pool_files(160)
    if fresh_rooms:
        files = R.libri_files("test-clean")
        selection = np.random.default_rng(seed).choice(
            len(files), size=160, replace=False
        )
        files = [files[i] for i in selection]
    speech = R.load_pool(files)
    fusion = jax.jit(
        lambda az, x, coords: fuse(az, spectrum(x, coords), PHYSICAL_SCALE)
    )
    noise = R.load_esc({5})
    stored = {
        k: []
        for k in (
            "channel0",
            "kind",
            "supported",
            "direction_error",
            "azimuth",
            "fused_azimuth",
            "fused_error",
            "none_head",
        )
    }
    for i in range(24):
        b = R.assemble(
            np.random.default_rng([seed, i]),
            3 + i % 6,
            16,
            bank,
            speech,
            noise,
            label_rir_support=True,
            source_metadata=True,
        )
        _, truth = R.source_targets(b["source_xyz"])
        for kind, s, d in zip(KINDS, (1, 1, 0, 0), (0, 1, 1, 0), strict=True):
            batch = {k: b[k] for k in ("spc", "rir", "dsp", "drir", "snr")}
            batch.update(keep_s=np.full(16, s, "f4"), keep_d=np.full(16, d, "f4"))
            wave = np.asarray(render(batch))
            if kind == "clean":
                supported = np.any(wave != 0, axis=(1, 2))
            x = features(wave)
            heads = [
                np.asarray(h)
                for h in predict(weights, x, b["mpe"], np.zeros((16, 1), "f4"))
            ]
            az = heads[0]
            error = abs(
                (R.grids()[0][az[:, :-1].argmax(1)] - truth[:, 0] + 180) % 360 - 180
            )
            fused = np.asarray(fusion(az, x, b["mics"].astype("f4")))
            stored["fused_azimuth"].append(fused)
            stored["fused_error"].append(
                abs(
                    (R.grids()[0][fused[:, :-1].argmax(1)] - truth[:, 0] + 180) % 360
                    - 180
                )
            )
            stored["channel0"].append(wave[:, :, 0])
            stored["kind"].append(np.full(16, kind))
            stored["supported"].append(supported & bool(s))
            stored["direction_error"].append(error)
            stored["azimuth"].append(az)
            stored["none_head"].append(
                np.stack([softmax(h, axis=1)[:, -1] for h in heads], axis=1)
            )
    data = {k: np.concatenate(v) for k, v in stored.items()}
    with tempfile.TemporaryDirectory() as td:
        audio, result = (Path(td) / n for n in ("channel.npy", "prob.npy"))
        np.save(audio, data.pop("channel0"))
        subprocess.run(
            [
                vad_python,
                "-IB",
                __file__,
                "detect",
                str(audio),
                str(detector),
                str(result),
            ],
            check=True,
        )
        data["vad_p"] = np.load(result)
    active = data["supported"]
    az = data["azimuth"]
    metrics = {}
    # Fixed before inspecting either evaluation panel. Use any positive chunk,
    # with the published speech probability threshold of 0.5.
    for key, emit in (
        ("native", az.argmax(1) != 37),
        ("vad_direction", data["vad_p"] >= 0.5),
        ("vad_spatial_readout", data["vad_p"] >= 0.5),
    ):
        err = data["fused_error" if key == "vad_spatial_readout" else "direction_error"]
        logit = data["fused_azimuth"] if key == "vad_spatial_readout" else az
        cells = {}
        for i, kind in enumerate(KINDS):
            ix = data["kind"] == kind
            pos = ix & active
            kept = pos & emit
            cells[kind] = dict(
                windows=int(ix.sum()),
                active=int(pos.sum()),
                emitted=int(emit[ix].sum()),
                false_positives=int((ix & ~active & emit).sum()),
                direction_only_hits=int((pos & (err <= 10)).sum()),
                all_active_hits=int((kept & (err <= 10)).sum()),
                conditional_mae=float(err[kept].mean()) if np.any(kept) else None,
                no_source_probabilities=data["none_head"][ix].mean(0).tolist(),
                direction_entropy_nats=float(
                    entr(softmax(logit[ix, :-1], axis=1)).sum(1).mean()
                ),
            )
        metrics[key] = dict(
            conditions=cells,
            recall=float(emit[active].mean()),
            precision=float(active[emit].mean()) if np.any(emit) else None,
            all_active_acc10=float((emit[active] & (err[active] <= 10)).mean()),
        )
    out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out.with_suffix(".npz"), **data)
    out.write_text(
        json.dumps(
            dict(
                seed=seed,
                checkpoint=digest(checkpoint),
                detector=digest(detector),
                bank_sha256=digest(bank_path),
                speech_split="test-clean" if fresh_rooms else "dev-clean",
                speech_files=[p.stem for p in files],
                fusion_scale=PHYSICAL_SCALE,
                protocol="independent research decoder",
                metrics=metrics,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "detect":
        np.save(sys.argv[4], silero(np.load(sys.argv[2]), Path(sys.argv[3])))
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("checkpoint", type=Path)
        p.add_argument("vad_python", type=Path)
        p.add_argument("detector", type=Path)
        p.add_argument("output", type=Path)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--fresh-rooms", type=Path)
        a = p.parse_args()
        evaluate(
            a.checkpoint, a.seed, a.vad_python, a.detector, a.output, a.fresh_rooms
        )
