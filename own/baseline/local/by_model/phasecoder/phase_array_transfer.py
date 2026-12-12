"""Paired Small training with independent speech crops and controlled array variation."""

import argparse
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_fixed_fit import R, RUN, relative_phase, resources
from phase_factorial import measure
from phase_pipeline_data import direct_filter
from phase_pipeline_stream import room
from phase_pipeline_subset import layout, make_bank
from phase_pipeline_train import PLAN, measured_gpu, independent_rooms
from phase_reference import public
from phase_scratch import functions
import jax
import jax.numpy as jnp
import numpy as np
import optax
import soundfile as sf

OUT = RUN / "array-transfer"
BATCH = 32
MICRO = 16
STAGES = ("directions", "spacing", "geometry", "rooms")
ARMS = ("native", "relative")
REFERENCE = layout(861)


def prepare():
    resources("cpu")
    OUT.mkdir(exist_ok=True)
    path = OUT / "calibrated.npz"
    ids = list(range(501003, 501003 + 6 * 96, 6))
    if path.exists():
        digest = json.loads((OUT / "rooms.json").read_text())["sha256"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        return
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as workers:
        scenes = list(workers.map(room, ids))
    R.write_shard(path, scenes)
    R.write_json(
        OUT / "rooms.json",
        dict(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            measurements=[dict(room=i, target=s["rt60"], measured=s["measured_rt60"]) for i, s in scenes],
        ),
    )


class Speech:
    def __init__(self):
        files = R.libri_files("train-clean-100")
        excluded = {
            r["utterance"]
            for panel in json.loads(
                (RUN.parent / "phase-pipeline-20261211/subset-manifest.json").read_bytes()
            ).values()
            for r in panel
        }
        files = [p for p in files if p.stem not in excluded]
        pick = np.random.default_rng(81307).choice(len(files), 512, replace=False)
        self.names, self.pcm, self.offsets = [], [], []
        for i in pick:
            path = files[i]
            samples, sr = sf.read(path, dtype="int16")
            assert sr == R.FS
            power = np.r_[0.0, np.cumsum(samples.astype("f8") ** 2)]
            starts = np.arange(512, len(samples) - R.FRAME + 1, 160)
            parts = starts[:, None] + np.arange(0, R.FRAME, 1000)
            good = ((power[parts + 1000] - power[parts]) / 1000 > (0.008 * 32768) ** 2).all(1)
            if good.any():
                self.names.append(path.stem)
                self.pcm.append(samples)
                self.offsets.append(starts[good])

    def draw(self, rng, history):
        ids = rng.integers(len(self.pcm), size=MICRO)
        positions = [int(rng.choice(self.offsets[i])) for i in ids]
        contexts = np.zeros((MICRO, R.FRAME + history), "i2")
        for j, (i, off) in enumerate(zip(ids, positions)):
            chunk = self.pcm[i][max(0, off - history) : off + R.FRAME]
            contexts[j, -len(chunk) :] = chunk
        return contexts, np.column_stack((ids, positions))


@jax.jit
def direct_wave(contexts, rir):
    size = 4608
    shared = jnp.fft.rfft(contexts.astype(jnp.float32) / 32768, n=size)
    transfer = jnp.fft.rfft(rir, n=size)
    return jnp.fft.irfft(shared[:, None] * transfer, n=size)[:, :, 512:4512].transpose(0, 2, 1)


def draw(speech, win, render, step, micro):
    rng = np.random.default_rng([17358, step, micro])
    stage = min(step // 1024, 3)
    # Retain the previous distributions while adding one source of variation at a time.
    kind = int(rng.integers(stage + 1))
    if kind == 3:
        contexts, crops = speech.draw(rng, R.LH - 1)
        b = R.assemble(
            rng,
            6,
            MICRO,
            win,
            list(contexts),
            None,
            fixed_layout=True,
            label_rir_support=True,
            aligned_contexts=True,
            provenance=True,
        )
        wave = render({k: b[k] for k in ("spc", "rir", "keep_s")})
        ids = b["entry_index"]
        return wave, b["mics"], b["lab"], crops, ids, kind

    xyz = REFERENCE if kind < 2 else layout(1200000 + 2 * step + micro)
    if kind == 1:
        xyz = xyz * rng.uniform(0.6, 1.45)
    # Each minibatch shares the array. Positions and speech are independent per row.
    az = rng.uniform(-np.pi, np.pi, MICRO)
    el = rng.uniform(-np.pi / 4, np.pi / 4, MICRO)
    distance = rng.uniform(0.4, 2.4, (MICRO, 1))
    src = distance * np.stack((np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)), axis=1)
    y, _ = R.source_targets(src)
    rir = np.zeros((MICRO, 6, 512), "f4")
    for j, s in enumerate(src):
        h = direct_filter(xyz, s)
        rir[j, :, : h.shape[1]] = h
    contexts, crops = speech.draw(rng, 512)
    wave = direct_wave(contexts, rir)
    dropped = rng.random(MICRO) < R.P_SPEECH_DROP
    y[dropped] = (R.NO_AZ, R.NO_EL, R.NO_DI)
    wave = wave * jnp.asarray(~dropped)[:, None, None]
    ids = -1 - (step * BATCH + micro * MICRO + np.arange(MICRO))
    return wave, np.broadcast_to(xyz, (MICRO, 6, 3)), y, crops, ids, kind


def train(until):
    resources("gpu", start=True)
    assert jax.default_backend() == "gpu"
    prepare()
    ctx = public(712)
    hp, graph, initial, rest, utils = ctx
    render = R.make_fns(graph, rest, hp, utils)["wave"]
    pred, grad, apply, tx = functions(ctx, "reference")
    state = tuple((initial, tx.init(initial)) for _ in ARMS)
    speech = Speech()
    win = R.Window()
    win.keys = [0]
    win.shards = {0: R.load_shard(OUT / "calibrated.npz")}
    win.counts = [len(win.shards[0]["room"])]
    config = dict(
        seed=712,
        batch=BATCH,
        micro=MICRO,
        arms=ARMS,
        stages=STAGES,
        stage_updates=1024,
        training_files=speech.names,
        room_sha256=json.loads((OUT / "rooms.json").read_text())["sha256"],
        schedule=PLAN,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    config_path = OUT / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != json.loads(json.dumps(config)):
        raise ValueError("Restart configuration differs")
    R.write_json(config_path, config)
    step = 0
    elapsed = 0.0
    save_path = OUT / "resume.npz"
    if save_path.exists():
        state, n, t = R.tree_load(save_path, (state, np.int32(0), np.float32(0)))
        step, elapsed = int(n), float(t)

    @jax.jit
    def encode(w, xyz):
        raw = utils.get_mag_phase_features(w, hparams=hp)
        return raw, relative_phase(raw, xyz)

    plus = jax.jit(lambda a, b: jax.tree.map(lambda x, y: (x + y) * 0.5, a, b))
    empty = jnp.zeros((MICRO, 1))
    panels, _ = make_bank()
    panels.update(independent_rooms(render))
    held = {}
    for name, (w, c, y, t) in panels.items():
        views = [encode(q, xyz) for q, xyz in zip(np.split(w, 4), np.split(c, 4))]
        held[name] = (list(map(np.concatenate, zip(*views))), R.mpe_batch(c).astype("f4"), y, t)
    del panels

    def evaluate():
        results = {}
        for arm, (params, _) in enumerate(state):
            rows = {}
            for name, (views, m, y, t) in held.items():
                outputs = [
                    pred(params, xx, mm, empty) for xx, mm in zip(np.split(views[arm], 4), np.split(m, 4))
                ]
                logits = list(map(np.concatenate, zip(*outputs)))
                rows[name] = measure(logits, y, t)
                rows[name]["mean_no_source_probability"] = float(jax.nn.softmax(logits[0])[:, 37].mean())
            results[ARMS[arm]] = rows
        return results

    if not step:
        R.write_json(OUT / "initial.json", evaluate())
    began = time.monotonic()
    records, losses = [], []
    while step < until:
        if step % 8 == 0:
            resources("gpu")
        acc = [None, None]
        values = []
        for micro in range(BATCH // MICRO):
            wave, xyz, y, crops, rir, kind = draw(speech, win, render, step, micro)
            views = encode(wave, xyz.astype("f4"))
            m = R.mpe_batch(xyz).astype("f4")
            for i, (params, _) in enumerate(state):
                loss, g = grad(params, views[i], m, empty, y, np.float32(1))
                values.append(float(loss))
                acc[i] = g if acc[i] is None else plus(acc[i], g)
            records.append(np.column_stack((crops, rir, np.full(MICRO, kind), y[:, 0])))
        losses.append(np.reshape(values, (-1, len(ARMS))).mean(0))
        lr = np.float32(R.lr_at(PLAN, 1, step))
        old = state
        state = tuple(apply(p, mom, g, lr) for (p, mom), g in zip(state, acc))
        step += 1
        if step % 256 == 0 or step == until:
            norms = [float(optax.global_norm(g)) for g in acc]
            delta = [
                float(optax.global_norm(jax.tree.map(jnp.subtract, v[0], p[0]))) for v, p in zip(state, old)
            ]
            mean = np.mean(losses, axis=0)
            if not np.isfinite([*norms, *delta, *mean]).all() or min(delta) <= 0:
                raise FloatingPointError("Invalid optimizer update")
            result = evaluate()
            clock = elapsed + time.monotonic() - began
            with R.atomic_output(OUT / f"draws-{step:05d}.npz", "wb") as f:
                np.savez_compressed(
                    f, draws=np.concatenate(records).astype("i4"), first_step=step - len(losses)
                )
            R.write_json(
                OUT / f"step-{step:05d}.json",
                dict(
                    step=step,
                    lr=float(lr),
                    shared_gpu_wall_seconds=clock,
                    loss=mean.tolist(),
                    grad_norm=norms,
                    parameter_update_norm=delta,
                    gpu=measured_gpu(),
                    panels=result,
                ),
            )
            if step == until or step % 1024 == 0:
                for arm, (params, _) in zip(ARMS, state):
                    R.tree_save(OUT / f"{arm}.npz", params)
            R.tree_save(save_path, (state, np.int32(step), np.float32(clock)))
            print(
                step,
                [(arm, result[arm]["utterance"]["hits"], result[arm]["array"]["hits"]) for arm in ARMS],
                flush=True,
            )
            losses, records = [], []


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--until", type=int, default=4096)
    args = p.parse_args()
    if args.prepare:
        prepare()
    else:
        with ExitStack() as leases:
            for name in ("large-gpu.lock", "dicow-second-gpu.lock"):
                f = leases.enter_context((R.ART / name).open("rb"))
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(args.until)
