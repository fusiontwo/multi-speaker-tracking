"""Evaluate an independent speech detector with native Small direction posteriors."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

KINDS = ("clean", "mixed", "distractor", "silence")


def vad_session(model):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])


def silero(windows, model, session=None):
    """One channel, independent 250 ms windows. Pad the last 32 ms chunk."""
    if session is None:
        session = vad_session(model)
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


@contextmanager
def activity_worker(python, model):
    """Keep the separate ONNX runtime resident. Only one request is in flight."""
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        with subprocess.Popen(
            [python, "-IBu", __file__, "stream", model, base],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as child:

            def detect(mono):
                np.save(base / "audio.npy", mono)
                child.stdin.write("score\n")
                child.stdin.flush()
                if child.stdout.readline().strip() != "done":
                    raise RuntimeError("Speech detector exited before writing scores")
                return np.load(base / "scores.npy")

            try:
                yield detect
            finally:
                child.stdin.close()
                if child.wait() != 0:
                    raise RuntimeError("Speech detector exited unsuccessfully")


def evaluate(
    checkpoint,
    seed,
    vad_python,
    detector,
    out,
    fresh_rooms=None,
    train_partition=False,
    batches=24,
    require_components=False,
):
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
    speech_split = "dev-clean"
    if train_partition:
        if fresh_rooms is None or fresh_rooms.resolve() == Path(R.VALBANK).resolve():
            raise ValueError("Supply a training RIR shard for calibration data")
        files = R.train_pool_files(seed, 320)
        speech_split = "train-clean-100"
    elif fresh_rooms:
        speech_split = "test-clean"
        files = R.libri_files("test-clean")
        selection = np.random.default_rng(seed).choice(
            len(files), size=160, replace=False
        )
        files = [files[i] for i in selection]
    speech = R.load_pool(files)
    fusion = jax.jit(
        lambda az, x, coords: fuse(az, spectrum(x, coords), PHYSICAL_SCALE)
    )
    folds = {1, 2, 3, 4} if train_partition else {5}
    noise = R.load_esc(folds)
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
    redraws = []
    for i in range(batches):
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
        if require_components:
            from phase_valid_components import ensure_components

            redraws.extend(ensure_components(b, render, speech, noise, seed, i))
        _, truth = R.source_targets(b["source_xyz"])
        for kind, s, d in zip(KINDS, (1, 1, 0, 0), (0, 1, 1, 0), strict=True):
            batch = {k: b[k] for k in ("spc", "rir", "dsp", "drir", "snr")}
            batch.update(keep_s=np.full(16, s, "f4"), keep_d=np.full(16, d, "f4"))
            wave = np.asarray(render(batch))
            if require_components:
                power = np.mean(wave.astype("f8") ** 2, axis=(1, 2))
                if kind in ("clean", "distractor"):
                    assert np.all(power > 1e-12)
                if kind == "silence":
                    assert not np.any(power)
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
                speech_split=speech_split,
                require_components=require_components,
                component_redraws=redraws,
                esc_folds=sorted(folds),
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
    elif sys.argv[1] == "stream":
        model = Path(sys.argv[2])
        directory = Path(sys.argv[3])
        session = vad_session(model)
        for request in sys.stdin:
            if request.strip() != "score":
                raise ValueError("Invalid detection request")
            np.save(
                directory / "scores.npy",
                silero(np.load(directory / "audio.npy"), model, session),
            )
            print("done", flush=True)
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("checkpoint", type=Path)
        p.add_argument("vad_python", type=Path)
        p.add_argument("detector", type=Path)
        p.add_argument("output", type=Path)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--fresh-rooms", type=Path)
        p.add_argument("--train-partition", action="store_true")
        p.add_argument("--batches", type=int, default=24)
        p.add_argument("--require-components", action="store_true")
        a = p.parse_args()
        evaluate(
            a.checkpoint,
            a.seed,
            a.vad_python,
            a.detector,
            a.output,
            a.fresh_rooms,
            a.train_partition,
            a.batches,
            a.require_components,
        )
