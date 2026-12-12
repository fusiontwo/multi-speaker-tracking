"""Matched Small ablation with a GCC-PHAT spatial spectrum added to the input CLS token."""

import argparse
import sys
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_recovery_panels import R
from phase_student_recovery import BATCH, CLEAN, NOISY


def spectrum(x, xyz):
    # No targets, activity flags or model output enter this estimate.
    mag, phase = jnp.split(x, 2, axis=-1)
    left, right = np.triu_indices(xyz.shape[1], 1)
    # Unit phasors are averaged over time with the original microphone magnitudes.
    spec = mag * jnp.exp(1j * phase)
    cross = (spec[:, :, :, left] * jnp.conj(spec[:, :, :, right])).sum(1)
    cross = cross / jnp.maximum(abs(cross), 1e-15)
    corr = jnp.fft.irfft(cross.transpose(0, 2, 1), n=1024)
    az, el = np.meshgrid(np.arange(-180, 180, 10), np.arange(-90, 91, 10))
    a, e = np.radians(az.ravel()), np.radians(el.ravel())
    steer = jnp.asarray(
        np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], axis=0), dtype=jnp.float32
    )
    lags = jnp.rint((xyz[:, right] - xyz[:, left]) @ steer * (4 * R.FS / 343)).astype(jnp.int32)
    response = jnp.take_along_axis(corr, lags % 1024, axis=2).mean(1).reshape(-1, len(el), 36).max(1)
    centered = response - response.mean(1, keepdims=True)
    return centered / jnp.maximum(centered.std(1, keepdims=True), 0.003)


def inference(model, hp, readout=None):
    _, _, _, u = R.import_official()
    g, p, r = nnx.split(model, nnx.Param, ...)

    @jax.jit
    def compute(w, coords, geo):
        x = u.get_mag_phase_features(w, hparams=hp)
        prof = spectrum(x, coords)
        network = nnx.merge(g, p, r)
        if readout is None:
            az = R.forward_logits(network, x, geo, spatial_token=prof)[0]
        else:
            az = readout(R.forward_logits(network, x, geo)[0], prof)
        return jax.nn.softmax(az)

    def predict(wave, xyz):
        out = []
        for i in range(0, len(wave), 32):
            w = wave[i : i + 32]
            n = len(w)
            w = np.pad(w, ((0, 32 - n), (0, 0), (0, 0)))
            coords = np.broadcast_to(xyz, (32, *xyz.shape)).copy()
            out.append(np.asarray(compute(w, coords.astype("f4"), R.mpe_batch(coords).astype("f4")))[:n])
        return np.concatenate(out)

    return predict


def train(out):
    out.mkdir(parents=True, exist_ok=True)
    ctx = R.build(R.SMALL)
    hp, g, init, rest, u = ctx
    panels, _ = P.collect(ctx, 128)
    win, _ = P.windows()
    pool = R.load_pool(R.train_pool_files(8, 640))
    esc = R.load_esc({1, 2, 3, 4})
    f = R.make_fns(g, rest, hp, u)
    tx = optax.adamw(1.0, **R.CFG["adamw"])
    weights = P.load_params(P.PARENT, init)
    mom = tx.init(weights)

    @jax.jit
    def prep(w, xyz):
        x = u.get_mag_phase_features(w, hparams=hp)
        return x, spectrum(x, xyz)

    def forward(p, x, geo, feature):
        return R.forward_logits(nnx.merge(g, p, rest), x, geo, spatial_token=feature)

    @jax.jit
    def update(p, m, x, geo, feature, lab, lr):
        def loss(p):
            az, di, el, _ = forward(p, x, geo, feature)
            return sum(
                weight * optax.softmax_cross_entropy_with_integer_labels(logits, lab[:, i]).mean()
                for logits, i, weight in [(az, 0, 1), (di, 2, 0.5), (el, 1, 1)]
            )

        loss, grad = jax.value_and_grad(loss)(p)
        d, m = tx.update(grad, m, p)
        return optax.apply_updates(p, jax.tree.map(lambda a: a * lr, d)), m, loss

    @jax.jit
    def eval_scores(p, x, geo, feature):
        return forward(p, x, geo, feature)[0]

    val = {}
    for name, (wave, xyz, _, t) in panels.items():
        parts = [
            jax.device_get(prep(wave[i : i + 32], xyz[i : i + 32].astype("f4")))
            for i in range(0, len(wave), 32)
        ]
        x, z = map(np.concatenate, zip(*parts))
        val[name] = (x, z, R.mpe_batch(xyz).astype("f4"), t)
    losses = []
    curve = []

    def evaluate(step):
        row = {
            "update": step,
            "panels": {},
            "without_spatial_feature": {},
            "loss": float(np.mean(losses)) if losses else None,
        }
        for name, (x, z, geo, t) in val.items():
            for key, prof in [("panels", z), ("without_spatial_feature", np.zeros_like(z))]:
                pred = np.concatenate(
                    [
                        np.asarray(
                            eval_scores(weights, x[j : j + 32], geo[j : j + 32], prof[j : j + 32])
                        )
                        for j in range(0, len(x), 32)
                    ]
                )
                row[key][name] = P.score(pred, t)
        curve.append(row)
        losses.clear()
        P.dump(
            "spatial-curve.json",
            dict(
                batch=BATCH,
                clean=CLEAN,
                noisy=NOISY,
                seed=164385,
                matched_control="training-curve.json/yaw_ce",
                history=curve,
            ),
        )
        print(step, row["panels"]["new_room4"]["all_acc10"], flush=True)

    evaluate(0)
    for i in range(CLEAN + NOISY):
        rng = np.random.default_rng([164385, i])
        c = int(rng.integers(3, 9))
        if i and i % 512 == 0:
            pool = R.load_pool(R.train_pool_files(8 + i // 512, 640))
        b = R.assemble(rng, c, BATCH, win, pool, esc if i >= CLEAN else None, label_rir_support=True)
        x, z = prep(f["wave"](R.to_device(b)), b["mics"].astype("f4"))
        lr = np.float32(1e-5 + 4.5e-5 * (1 + np.cos(np.pi * i / CLEAN)) if i < CLEAN else 1e-5)
        weights, mom, value = update(weights, mom, x, b["mpe"], z, b["lab"], lr)
        losses.append(float(value))
        assert np.isfinite(losses[-1])
        n = i + 1
        if n in (16, 64, 128) or n % 256 == 0:
            evaluate(n)
        if n in (CLEAN, CLEAN + NOISY):
            R.tree_save(out / f"spatial-feature-{n}.npz", weights)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("output", type=Path)
    train(a.parse_args().output)
