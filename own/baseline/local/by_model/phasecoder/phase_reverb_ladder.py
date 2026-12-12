"""Same utterance and geometry across direct, first 50 ms, full, and mixed room responses."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_factorial import pair
from phase_physical_audit import phase_direction
from phase_pipeline_data import convolution, wave_stats
from phase_pipeline_stream import rt60
from phase_representation_probe import R, RUN, public, speech, ridge, fingerprint
from phase_room_continue import digest
from flax import nnx
import jax
import numpy as np
import pyroomacoustics as pra
from scipy.special import softmax

# Spawn inherits sys.path; archived experiment scripts include a CLI named queue.py.
sys.path[:] = [
    p
    for p in sys.path
    if not (Path(p) / "queue.py").is_file() or "followup-20261205" not in p
]

CACHE = Path("/dev/shm/phase-reverb-ladder-v1")
ROOMS = list(range(661203, 661203 + 24 * 6, 6))
MODELS = {
    "scratch": ("scratch-rooms", 8192),
    "progressive": ("native-rooms", 13312),
    "rotation": ("paired-rotation", 21504),
    "noisy": ("paired-noisy", 3072),
}


def prepare():
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(
        4, mp_context=multiprocessing.get_context("spawn")
    ) as workers:
        for rid, old, corrected in workers.map(pair, ROOMS):
            for tag, rec in (("scalar", old), ("calibrated", corrected)):
                R.write_shard(CACHE / f"{rid}-{tag}.npz", [(rid, rec)])


def impulse(sh, index):
    return (
        sh["rir"][sh["off"][index] : sh["off"][index + 1]]
        .reshape(8, -1)[:6]
        .astype("f4")
    )


def exact_direct(dims, mics, src, length):
    pra.constants.set("num_threads", 1)
    room = pra.ShoeBox(dims, fs=16000, max_order=0)
    room.add_source(src)
    room.add_microphone_array(mics.T)
    room.compute_rir()
    h = np.zeros((len(mics), length), "f4")
    for j, (response,) in enumerate(room.rir):
        h[j, : len(response)] = response
    return h


def examples():
    voices = speech()
    noise = next(
        x for x in R.load_esc({5}) if len(x) >= R.CTX and np.std(x[: R.CTX]) > 200
    )
    dry_noise = noise[: R.CTX].astype("f4") / 32768
    for number, rid in enumerate(ROOMS):
        sh = R.load_shard(CACHE / f"{rid}-calibrated.npz")
        old = R.load_shard(CACHE / f"{rid}-scalar.npz")
        for k in (0, 1):
            mic, src = sh["mics"][k, :6], sh["src"][k]
            xyz = mic - mic.mean(0)
            offset = src - mic.mean(0)
            full = impulse(sh, k)
            direct = exact_direct(sh["dims"][k], mic, src, full.shape[1])
            arrivals = 40 + np.linalg.norm(mic - src, axis=1) * 16000 / 343
            # One absolute time gate across channels, retaining inter-channel delays.
            boundary = int(np.ceil(arrivals.min() + 0.050 * 16000))
            early = full.copy()
            early[:, boundary:] = 0
            refl = full - direct
            energy = lambda h: float(np.square(h.astype("f8")).sum())
            db = lambda a, b: float(
                10 * np.log10(max(energy(a), 1e-20) / max(energy(b), 1e-20))
            )
            common = dict(
                room=rid,
                source=k,
                mic=xyz.tolist(),
                source_offset=offset.tolist(),
                reference_deg=float(np.degrees(np.arctan2(offset[1], offset[0]))),
                distance_m=float(np.linalg.norm(offset)),
                rt60_s=rt60(full),
                scalar_rt60_s=rt60(impulse(old, k)),
                target_rt60_s=float(sh["rt60"][k]),
                drr_db=db(direct, refl),
                early_late_db=db(early, full[:, boundary:]),
                cutoff_sample=boundary,
                tdoa_samples=(arrivals - arrivals[0]).tolist(),
                rir_sha256=fingerprint(full),
            )
            interference = convolution(dry_noise, impulse(sh, 1 - k))
            # Cross the same four voices and directions; reserve two different voices for the probe test.
            for v in (0, 1, 8, 9):
                dry, utt, speaker, start = voices[v]
                wave = convolution(dry, full)
                gain = np.sqrt(energy(wave) / energy(interference) / 10)  # fixed +10 dB
                waves = dict(
                    direct=convolution(dry, direct),
                    early=convolution(dry, early),
                    full=wave,
                    mixed=wave + gain * interference,
                    scalar=convolution(dry, impulse(old, k)),
                )
                for stage, audio in waves.items():
                    yield (
                        audio.astype("f4"),
                        xyz,
                        dict(
                            common,
                            stage=stage,
                            speaker=speaker,
                            voice=v,
                            utterance=utt,
                            crop=start,
                            dry_sha256=fingerprint(dry),
                            wave_sha256=fingerprint(audio.astype("f4")),
                            snr_db=10 if stage == "mixed" else None,
                            **wave_stats(audio, xyz),
                        ),
                    )


def score(probs, truth):
    error = abs((10 * probs[:, :37].argmax(1) - 180 - truth + 180) % 360 - 180)
    emit = probs.argmax(1) != 37
    p = probs[:, :37] / np.maximum(probs[:, :37].sum(1, keepdims=True), 1e-30)
    return dict(
        n=len(truth),
        forced_mae=float(error.mean()),
        forced_hits=int((error <= 10).sum()),
        emitted=int(emit.sum()),
        native_hits=int(((error <= 10) & emit).sum()),
        conditional_acc10=float((error[emit] <= 10).mean()) if emit.any() else None,
        native_mae=float(error[emit].mean()) if emit.any() else None,
        mean_none=float(probs[:, 37].mean()),
        entropy_nats=float((-p * np.log(np.maximum(p, 1e-30))).sum(1).mean()),
    )


def assess(out, extra):
    hp, g, init, r, u = public()
    cu, hm, _, _ = R.import_official()
    models = {
        "release": cu.load_model(checkpoint_path=Path(R.tb.CKPT), hparams=hm.HParams())
    }
    paths = {name: RUN / sub / f"weights-{n}.npz" for name, (sub, n) in MODELS.items()}
    paths.update(extra)
    for name, path in paths.items():
        models[name] = nnx.merge(g, R.tree_load(path, init), r)
    rows = []
    waves = []
    coords = []
    for w, xyz, row in examples():
        waves.append(w)
        coords.append(xyz)
        rows.append(row)
    (out / "scenes.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    )
    truth = np.array([x["reference_deg"] for x in rows])
    stages = np.array([x["stage"] for x in rows])
    rooms = np.array([x["room"] for x in rows])
    voice = np.array([x["voice"] for x in rows])
    features = jax.jit(lambda w: u.get_mag_phase_features(w, hparams=hp))
    xs = [
        np.array(features(np.stack(waves[i : i + 16]))) for i in range(0, len(rows), 16)
    ]
    phys = np.concatenate(
        [
            phase_direction(x, np.stack(coords[i : i + len(x)]))
            for i, x in zip(range(0, len(rows), 16), xs)
        ]
    )
    raw = {"physics": phys, "truth": truth}
    summary = {"physics": {}}
    for stage in sorted(set(stages)):
        mask = stages == stage
        errors = abs((phys[mask] - truth[mask] + 180) % 360 - 180)
        summary["physics"][stage] = dict(
            n=len(errors),
            forced_hits=int((errors <= 10).sum()),
            forced_mae=float(errors.mean()),
        )
    for name, model in models.items():

        @jax.jit
        def predict(x, m):
            trace = {}
            a, _, _, h = R.forward_logits(model, x, m, stages=trace)
            return dict(
                az=a,
                spatial=h,
                **{k: v for k, v in trace.items() if k.startswith("block")},
            )

        saved = defaultdict(list)
        for i, x in zip(range(0, len(rows), 16), xs):
            for k, v in predict(
                x, R.mpe_batch(np.stack(coords[i : i + 16])).astype("f4")
            ).items():
                saved[k].append(np.asarray(v))
        p = softmax(np.concatenate(saved.pop("az")), axis=1)
        raw[name] = p
        summary[name] = {
            s: score(p[stages == s], truth[stages == s]) for s in sorted(set(stages))
        }
        # Fit only on direct sound, with disjoint rooms AND speakers in each test.
        fit = (voice < 8) & (rooms < ROOMS[16]) & (stages == "direct")
        masks = {
            s: (voice >= 8) & (rooms >= ROOMS[16]) & (stages == s)
            for s in sorted(set(stages))
        }
        target = np.stack(
            (np.cos(np.radians(truth)), np.sin(np.radians(truth))), axis=1
        )
        for layer, chunks in saved.items():
            reps = np.concatenate(chunks)
            est = ridge(reps[fit], target[fit], {s: reps[m] for s, m in masks.items()})
            for s, xy in est.items():
                e = abs(
                    (np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) - truth[masks[s]] + 180)
                    % 360
                    - 180
                )
                summary[name][s].setdefault("layer_probe", {})[layer] = dict(
                    n=len(e), hits=int((e <= 10).sum()), mae=float(e.mean())
                )
    np.savez_compressed(out / "predictions.npz", **raw)
    R.write_json(
        out / "scores.json",
        dict(
            scores=summary,
            weights={k: digest(v) for k, v in paths.items()},
            scenes_sha256=digest(out / "scenes.jsonl"),
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--output", type=Path)
    ap.add_argument(
        "--extra", nargs=2, metavar=("NAME", "WEIGHTS"), action="append", default=[]
    )
    a = ap.parse_args()
    if a.prepare:
        prepare()
    if a.output:
        a.output.mkdir(exist_ok=True, parents=True)
        assess(a.output, {k: Path(v) for k, v in a.extra})
