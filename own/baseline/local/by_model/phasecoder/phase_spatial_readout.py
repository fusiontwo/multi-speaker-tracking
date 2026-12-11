"""Fit a positive spatial likelihood scale on training rooms with a frozen Small backbone."""

import math
import sys
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_recovery_panels import R
from phase_spatial_feature import spectrum


def fuse(az, profile, scale):
    # Keep the learned binary speech/no-source log odds exactly fixed.
    shape = jnp.concatenate([profile, profile[:, :1]], axis=1)
    shifted = az[:, :37] + scale * shape
    total = jax.nn.logsumexp(az[:, :37], axis=1, keepdims=True)
    direction = shifted - jax.nn.logsumexp(shifted, axis=1, keepdims=True) + total
    return jnp.concatenate([direction, az[:, 37:]], axis=1)


def run():
    ctx = R.build(R.SMALL)
    hp, g, init, rest, u = ctx
    native = P.BASE / "local/by_model/phasecoder/training_runs/recovery-20261211/yaw_ce-5120.npz"
    p = P.load_params(native, init)
    f = R.make_fns(g, rest, hp, u)

    @jax.jit
    def get(w, xyz, geo):
        x = u.get_mag_phase_features(w, hparams=hp)
        return R.forward_logits(nnx.merge(g, p, rest), x, geo)[0], spectrum(x, xyz)

    train, _ = P.windows()
    pool = R.load_pool(R.train_pool_files(72, 640))
    esc = R.load_esc({1, 2, 3, 4})
    zs = []
    profiles = []
    ys = []
    for i in range(128):
        rng = np.random.default_rng([81708, i])
        c = int(rng.integers(3, 9))
        b = R.assemble(rng, c, 64, train, pool, esc if i % 2 else None, label_rir_support=True)
        z, prof = get(f["wave"](R.to_device(b)), b["mics"].astype("f4"), b["mpe"])
        active = b["lab"][:, 0] != 37
        zs.append(np.asarray(z)[active, :37])
        pr = np.asarray(prof)[active]
        profiles.append(np.c_[pr, pr[:, :1]])
        ys.append(b["lab"][active, 0])
    z, pr, y = map(np.concatenate, (zs, profiles, ys))
    z = z.astype("f8")
    pr = pr.astype("f8")

    def nll(a):
        logits = z + float(a) * pr
        return float((logsumexp(logits, axis=1) - logits[np.arange(len(y)), y]).mean())

    # Convex one-dimensional likelihood, with the zero-scale native model nested inside it.
    opt = minimize_scalar(nll, bracket=(0.0, 1.0), method="brent")
    assert opt.success and math.isfinite(opt.x)
    scale = float(max(0, opt.x))
    data, _ = P.collect(ctx, 128)
    stats = {}
    for name, (w, xyz, _, truth) in data.items():
        az = []
        sp = []
        for i in range(0, len(w), 32):
            a, b = get(
                w[i : i + 32], xyz[i : i + 32].astype("f4"), R.mpe_batch(xyz[i : i + 32]).astype("f4")
            )
            az.append(np.asarray(a))
            sp.append(np.asarray(b))
        a, b = np.concatenate(az), np.concatenate(sp)
        adjusted = np.asarray(fuse(a, b, scale))
        np.testing.assert_allclose(jax.nn.softmax(a)[:, 37], jax.nn.softmax(adjusted)[:, 37], atol=5e-6)
        shuffled = np.asarray(fuse(a, b[np.random.default_rng(911).permutation(len(b))], scale))
        stats[name] = {
            k: P.score(v, truth)
            for k, v in [("backbone", a), ("fitted", adjusted), ("wrong_scene_profile", shuffled)]
        }
    P.dump(
        "spatial-readout.json",
        dict(
            checkpoint=native.name,
            checkpoint_sha256=P.sha(native),
            scale=scale,
            train_seed=81708,
            examples=8192,
            active=len(y),
            native_nll=nll(0),
            fitted_nll=nll(scale),
            panels=stats,
        ),
    )


if __name__ == "__main__":
    run()
