"""Transfer test after expanding only speech content at the same 32 source locations."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf
from scipy import fft

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_fixed_fit import RUN, R, relative_phase, resources
from phase_pipeline_subset import make_bank, score
from phase_pipeline_data import direct_filter, convolution
from phase_reference import public
from phase_scratch import functions
import jax
import jax.numpy as jnp


def speech_files(paths, n):
    selected = []
    for index in np.random.default_rng(191912).permutation(len(paths)):
        p = paths[index]
        audio, sr = sf.read(p, dtype="float32")
        assert sr == 16000
        for off in range(16000, len(audio) - 4000, 4000):
            if (
                min(np.sqrt(np.mean(v * v)) for v in np.array_split(audio[off - 1000 : off + 4000], 5))
                <= 0.015
            ):
                continue
            dry = np.zeros(R.CTX, "f4")
            ctx = audio[max(0, off - R.LH + 1) : off + 4000]
            dry[-len(ctx) :] = ctx
            selected.append((p.stem, off, dry))
            break
        if len(selected) == n:
            return selected
    raise ValueError("Insufficient distinct speech files")


def fresh_crops(files, positions):
    """Render two independently sampled crops across all source positions per update."""
    filters = [direct_filter(np.array(row["xyz"]), np.array(row["src"])) for row in positions]
    history = max(h.shape[-1] for h in filters) - 1
    length = history + R.FRAME
    size = fft.next_fast_len(length)
    transfer = fft.rfft(
        np.stack([np.pad(h, ((0, 0), (0, history + 1 - h.shape[1]))) for h in filters]), n=size, axis=-1
    )
    audio = []
    for path in files:
        s, rate = sf.read(path, dtype="float32")
        assert rate == R.FS
        power = np.r_[0.0, np.cumsum(s.astype("f8") ** 2)]
        offsets = np.arange(max(history, 1000), len(s) - R.FRAME + 1, 80)
        chunks = offsets[:, None] + np.arange(-1000, R.FRAME, 1000)
        ok = ((power[chunks + 1000] - power[chunks]) / 1000 > 0.015**2).all(axis=1)
        if not np.any(ok):
            raise ValueError(f"No voiced crops in {path}")
        audio.append((s, offsets[ok]))

    def render(step):
        rng = np.random.default_rng([639251, step])
        waves = []
        for idx in rng.choice(len(audio), 2, replace=False):
            s, offsets = audio[idx]
            at = rng.choice(offsets)
            crop = s[at - history : at + R.FRAME]
            shared = fft.rfft(crop, n=size)
            wave = fft.irfft(shared * transfer, n=size, axis=-1)[..., history:length].transpose(0, 2, 1)
            if step == 0:
                dry = np.zeros(R.CTX, "f4")
                dry[-len(crop) :] = crop
                np.testing.assert_allclose(wave[0], convolution(dry, filters[0]), rtol=1e-4, atol=2e-6)
            waves.append(wave)
        return np.concatenate(waves)

    return render, sum(len(o) for _, o in audio)


def fit(until, fresh=False, restore=False):
    backend = "gpu" if restore else "cpu"
    resources(backend, start=restore)
    if jax.default_backend() != backend:
        raise RuntimeError(f"Expected {backend} backend")
    folder = RUN / (
        "native-phase-transfer" if restore else "utterance-fresh-small" if fresh else "utterance-small"
    )
    folder.mkdir(exist_ok=True)
    hp, _, weights, _, u = ctx = public()
    pred, grad, apply, tx = functions(ctx, "reference")
    mom = tx.init(weights)
    base = RUN / ("cpu-fixed-small-relative-phase/resume.npz" if restore else "fixed-small/resume.npz")
    weights, mom, parent, _ = R.tree_load(base, (weights, mom, np.int32(0), np.float32(0)))
    bank, manifest = make_bank()
    speaker = manifest["train"][0]["speaker"]
    excluded = {x["utterance"] for group in manifest.values() for x in group}
    paths = [
        p
        for p in R.libri_files("train-clean-100")
        if p.parent.parent.name == speaker and p.stem not in excluded
    ]
    dry = speech_files(paths, 40)
    online = None
    crop_count = 0
    if fresh:
        by_id = {p.stem: p for p in paths}
        online, crop_count = fresh_crops([by_id[i] for i, _, _ in dry[:24]], manifest["train"][::2])
    geo = bank["train"][1][0]
    feature = jax.jit(lambda w: u.get_mag_phase_features(w, hparams=hp))
    center_phase = jax.jit(relative_phase)

    def encode(w):
        return np.concatenate([np.asarray(feature(w[i : i + 16])) for i in range(0, len(w), 16)])

    panels = {}
    for name, (w, c, y, t) in bank.items():
        panels[name] = (encode(w), R.mpe_batch(c).astype("f4"), y, t)
    del bank
    for name, parts in [("expanded", dry[:24]), ("held_utterances", dry[24:])]:
        xs = []
        ys = []
        ts = []
        for row in manifest["train"][::2]:
            xyz = np.array(row["xyz"])
            src = np.array(row["src"])
            y, t = R.source_targets(src[None])
            h = direct_filter(xyz, src)
            waves = np.array([convolution(s, h) for _, _, s in parts])
            ys.extend([y[0]] * len(parts))
            ts.extend([t[0]] * len(parts))
            xs.append(encode(waves))
        x = np.concatenate(xs)
        m = R.mpe_batch(np.broadcast_to(geo, (len(x), *geo.shape))).astype("f4")
        panels[name] = x, m, np.array(ys), np.array(ts)
    R.write_json(
        folder / "config.json",
        dict(
            parent_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),
            parent_step=int(parent),
            new_train=[(i, n) for i, n, _ in dry[:24]],
            held=[(i, n) for i, n, _ in dry[24:]],
            batch=64,
            lr=0.0003,
            room="unchanged direct 6ch",
            speaker=speaker,
            crop_mode="fresh location-balanced" if fresh else "fixed",
            available_crops=crop_count if fresh else 24,
            **(
                dict(
                    training_phase="reference fraction 1 to 0 over 512 updates; then native",
                    backend=backend,
                    native_eval=True,
                )
                if restore
                else {}
            ),
        ),
    )
    state = folder / "resume.npz"
    step = 0
    if state.exists():
        weights, mom, n = R.tree_load(state, (weights, mom, np.int32(0)))
        step = int(n)

    def evaluate(step):
        result = {}
        for name, (x, m, y, t) in panels.items():
            chunks = [
                pred(weights, x[i : i + 16], m[i : i + 16], jnp.zeros((16, 1)))
                for i in range(0, len(y), 16)
            ]
            logits = list(map(np.concatenate, zip(*chunks)))
            result[name] = dict(
                n=len(y),
                **score(logits, y, t),
                mean_no_source_probability=float(jax.nn.softmax(logits[0])[:, 37].mean()),
            )
        R.write_json(folder / f"step-{step:05d}.json", dict(step=step, panels=result))
        print(
            step,
            result["expanded"]["hits"],
            result["held_utterances"]["hits"],
            result["utterance"]["hits"],
            flush=True,
        )

    if step == 0:
        evaluate(0)
    train, m, y, t = panels["expanded"]
    plus = jax.jit(lambda a, b: jax.tree.map(jnp.add, a, b))
    scale = jax.jit(lambda a: jax.tree.map(lambda v: v / 4, a))
    segment_start = time.monotonic()
    while step < until:
        if step % 8 == 0:
            resources(backend)
        epoch, i = divmod(step, len(y) // 64)
        rows = np.random.default_rng([8761, epoch]).permutation(len(y)).reshape(-1, 64)[i]
        if fresh:
            rows = np.tile(np.arange(32) * 24, 2)
            current = encode(online(step))
            if restore and step < 512:
                fraction = np.float32(1 - step / 512)
                current = np.concatenate(
                    [
                        np.asarray(center_phase(piece, np.broadcast_to(geo, (16, *geo.shape)), fraction))
                        for piece in np.split(current, 4)
                    ]
                )
        else:
            current = train[rows]
        total = None
        for batch_x, ix in zip(np.split(current, 4), np.split(rows, 4), strict=True):
            loss, h = grad(weights, batch_x, m[ix], jnp.zeros((16, 1)), y[ix], np.float32(1))
            total = h if total is None else plus(total, h)
        if not np.isfinite(float(loss)):
            raise ValueError("Nonfinite loss")
        weights, mom = apply(weights, mom, scale(total), np.float32(0.0003))
        step += 1
        if step in (32, 128, 256, 512, 1024, until) or (restore and step % 128 == 0):
            R.tree_save(state, (weights, mom, np.int32(step)))
            evaluate(step)
            if restore:
                with (folder / "segments.tsv").open("a") as log:
                    log.write(f"{step}\t{time.monotonic() - segment_start:.6f}\n")
                segment_start = time.monotonic()
                R.tree_save(folder / "weights.npz", weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--until", type=int, default=512)
    p.add_argument("--fresh", action="store_true")
    p.add_argument(
        "--restore-native",
        action="store_true",
        help="GPU training from relative-phase CPU fit to unmodified native inputs",
    )
    args = p.parse_args()
    with ExitStack() as stack:
        if args.restore_native:
            for name in ("large-gpu.lock", "dicow-second-gpu.lock"):
                lease = stack.enter_context((R.ART / name).open("rb"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args.until, args.fresh or args.restore_native, args.restore_native)
