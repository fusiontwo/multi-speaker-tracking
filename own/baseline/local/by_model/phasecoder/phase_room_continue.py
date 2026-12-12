"""Continue the exported native Small and Adam state on fresh 3–8-channel speech scenes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_array_transfer import Speech
from phase_pipeline_data import direct_filter, convolution
from phase_fixed_fit import R, RUN, resources
from phase_factorial import measure
from phase_pipeline_stream import room
from phase_pipeline_subset import make_bank
from phase_pipeline_train import independent_rooms, measured_gpu, PLAN
from phase_progressive_small import OUT as PARENT
from phase_reference import public
from phase_scratch import functions
import jax
import jax.numpy as jnp
import numpy as np
import optax
import soundfile as sf

OUT = RUN / "native-rooms"
START = 5120
END = 13312
MICRO = 8
GROUPS = 8


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        for group in range(GROUPS):
            path = OUT / f"rooms-{group}.npz"
            receipt = path.with_suffix(".json")
            if receipt.exists():
                assert digest(path) == json.loads(receipt.read_text())["sha256"]
                continue
            resources("cpu")
            ids = np.arange(32) + 550000 + 32 * group
            scenes = list(pool.map(room, ids.tolist()))
            R.write_shard(path, scenes)
            R.write_json(
                receipt,
                dict(
                    sha256=digest(path),
                    rooms=[
                        dict(id=i, channels=3 + i % 6, target=s["rt60"], measured=s["measured_rt60"])
                        for i, s in scenes
                    ],
                ),
            )
            print("calibrated", group, flush=True)


@jax.jit
def early_wave(dry, xyz, source, dimensions, wall):
    """Direct path plus six first-order image sources, finite fractional-delay filters."""
    eye = jnp.eye(3)
    low = source[:, None, :] - 2 * source[:, None, :] * eye
    high = source[:, None, :] + 2 * (dimensions - source)[:, None, :] * eye
    images = jnp.concatenate((source[:, None, :], low, high), axis=1)
    gain = jnp.broadcast_to(jnp.concatenate((jnp.ones(1), wall)), (len(source), 7))
    length = jnp.linalg.norm(images[:, None, :, :] - xyz[:, :, None, :], axis=-1)
    delay = 40 + length * 16000 / 343
    idx = jnp.floor(delay).astype(jnp.int32)[..., None] + jnp.arange(-40, 41)
    val = jnp.sinc(idx - delay[..., None]) * jnp.hanning(81) * gain[:, None, :, None] / length[..., None]
    h = jnp.zeros((len(dry), xyz.shape[1], 1536), dtype=jnp.float32)
    h = h.at[
        jnp.arange(len(dry))[:, None, None, None], jnp.arange(xyz.shape[1])[None, :, None, None], idx
    ].add(val)
    # The discarded prefix exceeds every supported image delay, including the sinc window.
    length = 5600
    spectrum = jnp.fft.rfft(dry.astype(jnp.float32) / 32768, n=length)
    output = jnp.fft.irfft(spectrum[:, None, :] * jnp.fft.rfft(h, n=length), n=length)
    return output[:, :, 1536:5536].transpose(0, 2, 1)


def validate_early():
    rng = np.random.default_rng(3507)
    dims = np.array([6, 7, 3], "f4")
    xyz = (rng.uniform(-0.08, 0.08, (6, 3)) + [3, 3, 1.5]).astype("f4")
    src = np.array([3.6, 2.1, 1.7], "f4")
    wall = np.array([0.28, 0.31, 0.35, 0.42, 0.46, 0.51], "f4")
    dry = rng.integers(-6000, 6001, 5536, dtype="i2")
    ctx = np.zeros(R.CTX, "f4")
    ctx[-len(dry) :] = dry.astype("f4") / 32768
    expected = convolution(ctx, direct_filter(xyz, src))
    for j, gain in enumerate(wall):
        image = src.copy()
        axis = j % 3
        image[axis] = 2 * (dims[axis] if j >= 3 else 0) - src[axis]
        expected += gain * convolution(ctx, direct_filter(xyz, image))
    result = np.asarray(early_wave(dry[None], xyz[None], src[None], dims, wall))[0]
    np.testing.assert_allclose(result, expected, atol=5e-5, rtol=1e-4)
    return float(np.max(np.abs(result - expected)))


class SegmentSpeech(Speech):
    def __init__(self, files):
        # Speech.draw expects int16 recordings and sample indices with a voiced 250 ms target.
        self.names, self.pcm, self.offsets = [], [], []
        for p in files:
            s, sr = sf.read(p, dtype="int16")
            assert sr == 16000
            energy = np.r_[0.0, np.cumsum(s.astype("f8") ** 2)]
            starts = np.arange(1536, len(s) - R.FRAME + 1, 160)
            parts = starts[:, None] + np.arange(0, R.FRAME, 1000)
            ok = ((energy[parts + 1000] - energy[parts]) / 1000 > (0.008 * 32768) ** 2).all(1)
            if ok.any():
                self.names.append(p.stem)
                self.pcm.append(s)
                self.offsets.append(starts[ok])


def example(step, speech, win, render):
    rng = np.random.default_rng([318907, step])
    channels = int(rng.integers(3, 9))
    kind = int(rng.choice(3, p=[0.25, 0.375, 0.375]))  # direct, first order, calibrated full RIR
    if kind == 2:
        # Match the calibrated microphone subset for every full room.
        s = win.shards[0]
        ids = np.flatnonzero(3 + s["room"] % 6 == channels)
        indices = rng.choice(ids, 16)
        dry, crops = speech.draw(rng, R.LH - 1)
        b = R.assemble(
            rng,
            channels,
            16,
            win,
            list(dry),
            None,
            aligned_contexts=True,
            fixed_layout=True,
            label_rir_support=True,
            entry_ids=indices,
        )
        wave = render({k: b[k] for k in ("spc", "rir", "keep_s")})
        return wave, b["mics"], b["lab"], crops, 2 * s["room"][indices] + indices % 2, kind
    dry, crops = speech.draw(rng, 1536)
    dims = rng.uniform([4, 4, 2.8], [9, 9, 4])
    center = rng.uniform([1.3, 1.3, 1.1], dims - [1.3, 1.3, 1.1])
    xyz = rng.normal(size=(channels, 3))
    xyz -= xyz.mean(0)
    xyz *= rng.uniform(0.04, 0.09) / np.linalg.norm(xyz, axis=1).max()
    mic = np.broadcast_to(xyz, (16, channels, 3)).astype("f4")
    source = rng.uniform([0.2] * 3, dims - 0.2, size=(16, 3))
    # Avoid the near singularity, independent of direction and held-out targets.
    close = np.linalg.norm(source - center, axis=1) < 0.2
    source[close, 0] += 0.4
    wall = rng.uniform(0.15, 0.8, 6) if kind else np.zeros(6)
    wave = early_wave(
        dry, mic + center.astype("f4"), source.astype("f4"), dims.astype("f4"), wall.astype("f4")
    )
    y, _ = R.source_targets(source - center)
    drop = rng.random(16) < R.P_SPEECH_DROP
    wave = wave * jnp.asarray(~drop)[:, None, None]
    y[drop] = (37, 17, 12)
    return wave, mic, y, crops, -1 - (step * 16 + np.arange(16)), kind


def release_initialization(small):
    from flax import nnx
    from phase_rsl_public import CHECKPOINT, digest_roster
    from phase_student_recovery import compress

    loader, config, _, _ = R.import_official()
    source = Path(R.tb.CKPT)
    original = RUN.parents[1] / "models/phasecoder/source/checkpoints/v1"
    roster = {
        str(p.relative_to(original)): digest(p)
        for p in original.rglob("*")
        if p.is_file() and p.name != "_METADATA"
    }
    if digest_roster(roster) != CHECKPOINT or any(digest(source / k) != v for k, v in roster.items()):
        raise ValueError("Release checkpoint differs")
    model = loader.load_model(checkpoint_path=source, hparams=config.HParams())
    _, large, _ = nnx.split(model, nnx.Param, ...)
    return compress(small, large), CHECKPOINT


def train(until, scratch=False, fresh_transfer=False, fresh_progressive=False):
    resources("gpu", start=True)
    assert jax.default_backend() == "gpu"
    jax.config.update("jax_default_matmul_precision", "highest")
    hp, g, weights, rest, u = ctx = public()
    pred, grad, apply, tx = functions(ctx, "reference")
    render = R.make_fns(g, rest, hp, u)["wave"]
    parent = PARENT / "resume.npz"
    folder = RUN / "scratch-rooms" if scratch else OUT
    if fresh_transfer:
        folder = RUN / "fresh-release-small"
        weights, release_hash = release_initialization(weights)
    if fresh_progressive:
        folder = RUN / "fresh-progressive-small"
        parent_weights = PARENT / "weights-5120.npz"
        weights = R.tree_load(parent_weights, weights)
    continuation = not (scratch or fresh_transfer or fresh_progressive)
    folder.mkdir(exist_ok=True)
    s = folder / "resume.npz"
    state = weights, tx.init(weights), np.int32(0), np.float32(0)
    if s.exists() or continuation:
        state = R.tree_load(s if s.exists() else parent, state)
    weights, mom, n, t = state
    step = int(n)
    first = START if continuation else 0
    last = first + END - START
    assert first <= step <= until <= last
    elapsed = float(t) if s.exists() else 0.0
    # Check the parent is the native endpoint advertised for this continuation.
    if continuation:
        pr, _, par_step, _ = R.tree_load(parent, (weights, mom, np.int32(0), np.float32(0)))
        assert int(par_step) == START
        assert R.params_digest(pr) == R.params_digest(R.tree_load(PARENT / "weights-5120.npz", weights))
        del pr
    files = R.libri_files("train-clean-100")
    manifest = json.loads((RUN.parent / "phase-pipeline-20261211/subset-manifest.json").read_text())
    exclude = {row["utterance"] for panel in manifest.values() for row in panel}
    files = [p for p in files if p.stem not in exclude]
    files = [files[i] for i in np.random.default_rng(19586).permutation(len(files))[:4096]]
    blocs = len(files) // 256
    config = dict(
        renderer_max_abs_error=validate_early(),
        parent_sha256=digest(parent) if continuation else None,
        code_sha256=digest(Path(__file__)),
        batch=16,
        micro=MICRO,
        start=first,
        end=last,
        files=[p.stem for p in files],
        stage="clean; native Small only",
        native_inputs=True,
        generated_room_groups=GROUPS,
        lr=PLAN,
        schedule="Every 512 updates change the dry source pool; every 1024 updates change the calibrated room bank; same three-head objective",
    )
    if scratch:
        config["initialization"] = "random native Small; fresh AdamW and clean-stage warm-up"
        config["paired_transfer_scene_offset"] = START
    if fresh_transfer:
        config.update(
            initialization="compressed public 6M; fresh AdamW; clean warm-up from zero",
            release_roster_sha256=release_hash,
            paired_transfer_scene_offset=START,
        )
    if fresh_progressive:
        config.update(
            initialization="progressive 5120 weights only; fresh AdamW and warm-up",
            parent_weights_sha256=digest(parent_weights),
            paired_transfer_scene_offset=START,
        )
    path = folder / "config.json"
    if path.exists():
        saved = json.loads(path.read_text())
        # Completed trajectories can be inspected with a newer entry point without rewriting provenance.
        if step == until and {**saved, "code_sha256": config["code_sha256"]} == config:
            return
        if saved != config:
            raise ValueError("Configuration differs")
    else:
        R.write_json(path, config)
    features = jax.jit(lambda w: u.get_mag_phase_features(w, hparams=hp))
    mean = jax.jit(lambda a, b: jax.tree.map(lambda v, w: (v + w) * 0.5, a, b))
    empty = jnp.zeros((MICRO, 1))
    bank, _ = make_bank()
    bank.update(independent_rooms(render))
    panels = {
        k: (
            np.concatenate([np.asarray(features(q)) for q in np.split(w, 8)]),
            R.mpe_batch(c).astype("f4"),
            y,
            t,
        )
        for k, (w, c, y, t) in bank.items()
    }
    del bank
    prior_room = prior_pool = None
    win = R.Window()
    win.keys = [0]
    start = time.monotonic()
    records = []
    losses = []
    while step < until:
        if step % 8 == 0:
            resources("gpu")
        room_group = (step - first) // 1024
        if room_group != prior_room:
            shard = OUT / f"rooms-{room_group}.npz"
            receipt = shard.with_suffix(".json")
            if not receipt.exists():
                print("Waiting for calibrated room group", room_group, flush=True)
            while not receipt.exists():
                time.sleep(5)
                resources("gpu")
            assert digest(shard) == json.loads(receipt.read_text())["sha256"]
            win.shards = {0: R.load_shard(shard)}
            win.counts = [len(win.shards[0]["room"])]
            prior_room = room_group
        pool_id = ((step - first) // 512) % blocs
        if pool_id != prior_pool:
            speech = SegmentSpeech(files[pool_id * 256 : (pool_id + 1) * 256])
            ids = np.array([config["files"].index(k) for k in speech.names])
            prior_pool = pool_id
        wave, xyz, y, crops, rir, kind = example(START + step - first, speech, win, render)
        x = features(wave)
        m = R.mpe_batch(xyz).astype("f4")
        hs = []
        for i in (0, MICRO):
            loss, h = grad(
                weights, x[i : i + MICRO], m[i : i + MICRO], empty, y[i : i + MICRO], np.float32(1)
            )
            hs.append(h)
            losses.append(float(loss))
        h = mean(*hs)
        lr = np.float32(R.lr_at(PLAN, 1, step))
        old = weights
        weights, mom = apply(weights, mom, h, lr)
        records.append(
            np.column_stack(
                (ids[crops[:, 0]], crops[:, 1], rir, np.full(16, kind), np.full(16, xyz.shape[1]), y[:, 0])
            )
        )
        step += 1
        if step % 256 == 0 or step == until:
            norm = float(optax.global_norm(h))
            delta = float(optax.global_norm(jax.tree.map(jnp.subtract, weights, old)))
            if not np.isfinite([*losses, norm, delta]).all() or delta <= 0:
                raise FloatingPointError("Invalid update")
            scores = {}
            for k, (xx, mm, yy, tt) in panels.items():
                logits = [pred(weights, a, b, empty) for a, b in zip(np.split(xx, 8), np.split(mm, 8))]
                scores[k] = measure(list(map(np.concatenate, zip(*logits))), yy, tt)
            clock = elapsed + time.monotonic() - start
            R.write_json(
                folder / f"step-{step:05d}.json",
                dict(
                    step=step,
                    loss=float(np.mean(losses)),
                    lr=float(lr),
                    grad_norm=norm,
                    parameter_update_norm=delta,
                    panels=scores,
                    gpu_wall_seconds=clock,
                    device=measured_gpu(),
                ),
            )
            with R.atomic_output(folder / f"draws-{step:05d}.npz", "wb") as f:
                np.savez_compressed(
                    f, draws=np.concatenate(records).astype("i4"), first_step=step - len(records)
                )
            R.tree_save(s, (weights, mom, np.int32(step), np.float32(clock)))
            if step % 1024 == 0 or step == until:
                R.tree_save(folder / f"weights-{step}.npz", weights)
            print(
                step,
                scores["array"]["hits"],
                [scores[f"held_{c}ch_clean"]["hits"] for c in (4, 6, 8)],
                flush=True,
            )
            records = []
            losses = []


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--until", type=int)
    init = p.add_mutually_exclusive_group()
    init.add_argument(
        "--fresh-progressive",
        action="store_true",
        help="Reset optimizer and scheduler at the exported progressive Small weights",
    )
    init.add_argument(
        "--fresh-transfer",
        action="store_true",
        help="Use compressed release weights with fresh AdamW on the scratch scene order",
    )
    init.add_argument(
        "--scratch", action="store_true", help="Start a native Small at random on the same scenes"
    )
    args = p.parse_args()
    if args.prepare:
        prepare()
    else:
        with ExitStack() as locks:
            for name in ("large-gpu.lock", "dicow-second-gpu.lock"):
                f = locks.enter_context((R.ART / name).open("rb"))
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            default = (
                END - START if (args.scratch or args.fresh_transfer or args.fresh_progressive) else END
            )
            train(
                default if args.until is None else args.until,
                scratch=args.scratch,
                fresh_transfer=args.fresh_transfer,
                fresh_progressive=args.fresh_progressive,
            )
