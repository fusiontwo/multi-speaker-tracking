"""Matched physical panels and measurements for the independent Small recovery study."""

import hashlib
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from scipy.special import softmax, xlogy

BASE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE / "local/recipes"))
import phasecoder_1p5m_retrain_20261202 as R  # noqa: E402
import phasecoder_1p5m_gates_20261202 as gates  # noqa: E402

OUT = BASE / "audit/small-recovery-20261211"
PARENT = BASE / "audit/followup-20261205/phase-transfer/continuous_yaw-endpoint.npz"
REDRAWN = BASE / "local/by_model/phasecoder/training_runs/recovery-20261211/redrawn-99168.npz"
FINAL = BASE / "local/by_model/phasecoder/training_runs/independent-107727/small-107727.npz"


def dump(name, data):
    OUT.mkdir(exist_ok=True, parents=True)
    target = OUT / name
    tmp = target.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def load_params(path, template):
    # Adam checkpoints contain the original parameter tree under [0].
    with np.load(path) as f:
        tree = {name: f[f"{i:04d}"] for i, name in enumerate(f["__names__"].tolist())}
    paths, structure = jax.tree_util.tree_flatten_with_path(template)
    names = [jax.tree_util.keystr(p) for p, _ in paths]
    prefix = "" if names[0] in tree else "[0]"
    values = [tree[prefix + k] for k in names]
    assert all(v.shape == old.shape for v, (_, old) in zip(values, paths, strict=True))
    return jax.tree.unflatten(structure, list(map(jnp.asarray, values)))


def windows():
    train = R.Window()
    train.set(sorted(int(p.stem.split("-")[-1]) for p in R.RING.glob("shard-*.npz")), wait=False)
    dev = R.Window()
    dev.shards = {0: R.load_shard(R.VALBANK)}
    dev.keys = [0]
    dev.counts = [len(dev.shards[0]["length"])]
    return train, dev


def score(logits, truth):
    active = np.isfinite(truth)
    silence = ~active
    p = softmax(logits, axis=1)
    label = p.argmax(1)
    direction = logits[:, :37].argmax(1)
    emitted = active & (label != 37)
    err = np.abs((direction * 10 - 180 - truth + 180) % 360 - 180)

    def avg(x):
        return float(np.mean(x)) if x.size else None

    def pct(x):
        return 100 * float(np.mean(x)) if x.size else None

    return dict(
        n=len(truth),
        active=int(active.sum()),
        coverage=pct(label[active] != 37),
        silence_fp=pct(label[silence] != 37),
        direction_acc10=pct(err[active] <= 10),
        all_acc10=pct((err[active] <= 10) & (label[active] != 37)),
        mae=avg(err[active]),
        conditional_mae=avg(err[emitted]),
        none_active=avg(p[active, 37]),
        none_silent=avg(p[silence, 37]),
        entropy_active=avg(-xlogy(p[active], p[active]).sum(1)),
        hist_forced=np.bincount(direction[active], minlength=37).tolist(),
        hist_full=np.bincount(label[active], minlength=38).tolist(),
    )


def collect(knobs, count=128):
    hp, graph, params, rest, u = knobs
    funcs = R.make_fns(graph, rest, hp, u)
    train, dev = windows()
    train_files, dev_files = R.train_pool_files(0, 512), R.val_pool_files(160)
    assert {p.parent.parent.name for p in train_files}.isdisjoint(
        p.parent.parent.name for p in dev_files
    )
    pool, held = map(R.load_pool, [train_files, dev_files])
    data = {}
    physical = {}

    def scene(name, b):
        wave = np.asarray(funcs["wave"](R.to_device(b)))
        active = b["lab"][:, 0] != 37
        power = np.mean(wave.astype("f8") ** 2, axis=(1, 2))
        actual = b["source_xyz"] - b["mics"].mean(1)
        az = np.rad2deg(np.arctan2(actual[:, 1], actual[:, 0]))
        expected = np.abs(R.grids()[0][None, :] - az[:, None]).argmin(1)
        np.testing.assert_array_equal(expected[active], b["lab"][active, 0])
        assert np.all(power[~active] == 0)
        # Peak in a short window surrounding the direct path, compared with pair delays.
        dist = np.linalg.norm(actual[:, None, :] - b["mics"], axis=-1)
        lags = dist * (R.FS / 343) + 40
        lo = np.maximum(np.rint(lags).astype(int) - 3, 0)
        peaks = lo + np.take_along_axis(np.abs(b["rir"]), lo[:, :, None] + np.arange(7), axis=2).argmax(
            2
        )
        tdoa = peaks - peaks[:, :1] - (lags - lags[:, :1])
        physical[name] = dict(
            rows=len(wave),
            silent_label_nonzero_wave=int(np.count_nonzero(power[~active])),
            active_exact_zero=int(np.count_nonzero(power[active] == 0)),
            direction_target_mismatch=0,
            direct_window_pair_delay_p50_p95_samples=np.percentile(abs(tdoa), [50, 95]).tolist(),
            supervision=np.bincount(b["lab"][:, 0], minlength=38).tolist(),
        )
        data[name] = (wave, b["mics"], b["lab"], b["truth"][:, 0])

    for n, c, bank, voices, seed in [
        ("training", 4, train, pool, 95671),
        ("new_room4", 4, dev, held, 34826),
        ("new_room7", 7, dev, held, 34827),
    ]:
        scene(
            n,
            R.assemble(
                np.random.default_rng(seed),
                c,
                count,
                bank,
                voices,
                label_rir_support=True,
                source_metadata=True,
            ),
        )
    # Same source waveform and bearing, controlled changes only to microphone positions.
    rng = np.random.default_rng(43619)
    square = gates._gate3d_microphones(None, count, 4, geometry_rng=rng, continuous=True)
    free = gates._gate3d_microphones(rng, count, 4)
    for name, xyz in [("known_yaw", square), ("spacing", square * 1.6), ("new_array", free)]:
        dry, dist, _, labels, az = gates._gate3d_source_scene(
            np.random.default_rng(891), xyz, held, R.grids(), label_empty_context=True
        )
        f = jnp.fft.rfftfreq(R.NFFT, 1 / R.FS)
        h = jnp.exp(-2j * jnp.pi * f[None, None, :] * dist[:, :, None] / 343) / dist[:, :, None]
        w = jnp.fft.irfft(jnp.fft.rfft(dry, n=R.NFFT)[:, None, :] * h, n=R.NFFT)[
            :, :, R.LH - 1 : R.LH - 1 + 4000
        ]
        w = np.asarray(w.transpose(0, 2, 1)).copy()
        w[::13] = 0
        labels[::13] = (37, 17, 12)
        az[::13] = np.nan
        data[name] = (w, xyz, labels, az)
    return data, physical


def record_function(graph, rest, hp, u):
    @jax.jit
    def fn(weights, wave, xyz):
        x = u.get_mag_phase_features(wave, hparams=hp)
        stages = {}
        az, di, el, h = R.forward_logits(nnx.merge(graph, weights, rest), x, xyz, stages=stages)
        return az, di, el, h, stages

    return fn


def get_logits(fn, params, w, xyz):
    geo = R.mpe_batch(xyz).astype("f4")
    return np.concatenate(
        [np.asarray(fn(params, w[i : i + 32], geo[i : i + 32])[0]) for i in range(0, len(w), 32)]
    )
