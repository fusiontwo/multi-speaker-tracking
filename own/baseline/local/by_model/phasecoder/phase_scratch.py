"""Train matched, randomly initialized encoders using fresh rooms/crops on every update."""

import argparse
import sys
import time
from pathlib import Path
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_reference import R, save, public, WEIGHTS
from phase_spatial_feature import spectrum
from phase_spatial_readout import fuse

BATCH = 64
CLEAN = 12288
PHYSICAL_SCALE = 1.4691889720627898


def forward(network, x, geo, kind, profile=None, *, train=False):
    if kind in ("reference", "medium", "ordered"):
        prob = network(x, geo, train=train)
        h = prob[-1]
        return network.dense_azimuth(h), network.dense_elevation(h), network.dense_dist(h)
    a, d, e, _ = R.forward_logits(network, x, geo, layout="tile")
    return fuse(a, profile, PHYSICAL_SCALE) if kind.startswith("physics") else a, e, d


def functions(ctx, kind):
    hp, g, p, rest, u = ctx

    def logits(w, x, geo, profile, train=False):
        return forward(nnx.merge(g, w, rest), x, geo, kind, profile, train=train)

    tx = optax.adamw(1.0, **R.CFG["adamw"])

    @jax.jit
    def grad(w, x, m, prof, y, aux):
        def objective(v):
            a, e, d = logits(v, x, m, prof, train=True)
            parts = [
                optax.softmax_cross_entropy_with_integer_labels(z, y[:, i])
                for i, z in enumerate((a, e, d))
            ]
            loss = parts[0] + aux * (parts[1] + 0.5 * parts[2])
            if kind == "physics_balanced":
                # Activity term uses the same noisy inputs and all three original CE targets.
                binary = jax.nn.logsumexp(a[:, :37], axis=1) - a[:, 37]
                active = y[:, 0] != 37
                loss = loss + optax.sigmoid_binary_cross_entropy(
                    binary, active.astype("f4")
                ) * jnp.where(active, 0.5 / 0.95, 0.5 / 0.05)
            return loss.mean()

        return jax.value_and_grad(objective)(w)

    @jax.jit
    def apply(w, mom, gradients, lr):
        change, mom = tx.update(gradients, mom, w)
        return optax.apply_updates(w, jax.tree.map(lambda v: v * lr, change)), mom

    return jax.jit(logits), grad, apply, tx


def evaluation(bank, hp, u):
    @jax.jit
    def prep(w, xyz):
        x = u.get_mag_phase_features(w, hparams=hp)
        return x, spectrum(x, xyz)

    def parts(w, xyz):
        return [prep(w[i : i + 32], xyz[i : i + 32].astype("f4")) for i in range(0, len(w), 32)]

    out = {}
    for k in ("known_yaw", "new_room4", "new_room7", "new_array", "spacing"):
        w, xyz, y, t = bank[k]
        for name, order in [(k, None)] + (
            [(k + "_rewired", np.argsort(np.random.default_rng(77).random(xyz.shape[:2]), axis=1))]
            if k == "new_room4"
            else []
        ):
            wx = w if order is None else np.take_along_axis(w, order[:, None, :], axis=2)
            cx = xyz if order is None else np.take_along_axis(xyz, order[:, :, None], axis=1)
            out[name] = (parts(wx, cx), R.mpe_batch(cx).astype("f4"), t, y)
    return prep, out


def measure(fn, w, panels):
    report = {}
    for key, (pieces, geo, t, y) in panels.items():
        pred = [fn(w, x, geo[i * 32 : i * 32 + len(x)], prof) for i, (x, prof) in enumerate(pieces)]
        a, e, d = map(np.concatenate, zip(*pred))
        z = P.score(a, t)
        z["elevation_exact"] = float((e.argmax(1) == y[:, 1]).mean())
        z["distance_exact"] = float((d.argmax(1) == y[:, 2]).mean())
        report[key] = z
    return report


def run(noisy, ordered=False):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    ctx = public()
    hp, _, _, _, u = ctx
    train, _ = P.windows()
    pool = R.load_pool(R.train_pool_files(40, 640))
    esc = R.load_esc({1, 2, 3, 4}) if noisy else None
    panels, _ = P.collect(ctx, 128)
    prep, held = evaluation(panels, hp, u)
    render = R.make_fns(ctx[1], ctx[3], hp, u)["wave"]
    runs = {}
    arms = (
        ("physics_noisy", "physics_balanced")
        if noisy
        else ("reference", "corrected", "warmup", "medium", "physics_clean")
    )
    if ordered:
        arms = ("ordered",)
    for k in arms:
        context = R.build(R.MEDIUM, seed=712) if k == "medium" else ctx
        fn, grad, apply, tx = functions(context, k)
        weights = context[2]
        if noisy:
            wz, mo = R.tree_load(WEIGHTS / "physics-clean-adam.npz", (weights, tx.init(weights)))
        else:
            wz, mo = weights, tx.init(weights)
        runs[k] = [wz, mo, fn, grad, apply]
    history = []
    timings = []
    losses = {k: [] for k in arms}

    def record(n):
        entry = {
            k: dict(
                panels=measure(v[2], v[0], held), loss=float(np.mean(losses[k])) if losses[k] else None
            )
            for k, v in runs.items()
        }
        history.append(dict(step=n, arms=entry))
        for values in losses.values():
            values.clear()
        save(
            ("ordered" if ordered else "noisy" if noisy else "scratch") + "-curve.json",
            dict(
                batch=BATCH,
                seed=84751,
                init_seed=712,
                planned_steps=1024 if noisy else 4096 if ordered else CLEAN,
                parent_clean_step=4096 if noisy else None,
                clean_lr_horizon=CLEAN,
                history=history,
                throughput=timings,
            ),
        )
        print(
            n,
            [
                (
                    k,
                    round(v["panels"]["new_room4"]["direction_acc10"], 1),
                    round(v["panels"]["new_room4"]["coverage"], 1),
                )
                for k, v in entry.items()
            ],
            flush=True,
        )

    record(0)
    horizon = 1024 if noisy else CLEAN

    def batch(i, micro=0, count=BATCH):
        rng = np.random.default_rng([84751, int(noisy), i, micro])
        c = int(rng.integers(3, 9))
        b = R.assemble(rng, c, count, train, pool, esc, label_rir_support=True, source_metadata=ordered)
        w = render(R.to_device(b))
        if ordered:
            order = np.argsort(b["channel_indices"], axis=1)
            w = jnp.take_along_axis(w, order[:, None, :], axis=2)
            b["mics"] = np.take_along_axis(b["mics"], order[:, :, None], axis=1)
            b["mpe"] = np.take_along_axis(b["mpe"], order[:, :, None], axis=1)
        x, prof = prep(w, b["mics"].astype("f4"))
        return x, b["mpe"], prof, b["lab"]

    for i in range(4096 if ordered else horizon):
        if i % 512 == 0:
            pool = R.load_pool(R.train_pool_files(40 + i // 512, 640))
        x, m, z, y = batch(i)
        for k, v in runs.items():
            weight = max(0.02, min(1.0, i / 2048)) if k == "warmup" else 1.0
            loss, gr = v[3](v[0], x, m, z, y, np.float32(weight))
            losses[k].append(float(loss))
            assert np.isfinite(losses[k][-1])
            lr = (
                1e-5 * (1 - 0.1 * i / horizon)
                if noisy
                else min(1, (i + 1) / 2000) * (1e-5 + 4.5e-5 * (1 + np.cos(np.pi * i / horizon)))
            )
            v[0], v[1] = v[4](v[0], v[1], gr, np.float32(lr))
        n = i + 1
        if n in (64, 256) or n % 512 == 0:
            record(n)
        if not noisy and not ordered and n == 256:
            # Timed B512 optimizer steps, on a disposable fork. Four 128-sample microbatches, fresh RIRs.
            v = runs["reference"]
            w, om = v[:2]
            for j in range(12):
                start = time.perf_counter()
                gs = None
                for micro in range(4):
                    xx, mm, zz, yy = batch(100000 + j, micro, 128)
                    _, gg = v[3](w, xx, mm, zz, yy, np.float32(1))
                    gs = gg if gs is None else jax.tree.map(jnp.add, gs, gg)
                w, om = v[4](w, om, jax.tree.map(lambda q: q * 0.25, gs), np.float32(1e-4))
                jax.block_until_ready(w)
                timings.append(time.perf_counter() - start)
        for k in list(runs):
            done = n == horizon or (
                not noisy and k in ("medium", "physics_clean", "ordered") and n == 4096
            )
            if done:
                v = runs[k]
                R.tree_save(WEIGHTS / (k + ".npz"), v[0])
                if k == "physics_clean":
                    R.tree_save(WEIGHTS / "physics-clean-adam.npz", tuple(v[:2]))
                del runs[k]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    modes = a.add_mutually_exclusive_group()
    modes.add_argument("--noisy", action="store_true")
    modes.add_argument("--ordered", action="store_true")
    args = a.parse_args()
    run(args.noisy, args.ordered)
