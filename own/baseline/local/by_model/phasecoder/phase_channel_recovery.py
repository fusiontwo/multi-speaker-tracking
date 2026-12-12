"""Test whether a smooth array curriculum and a microphone-defined frame retain direction information."""

import argparse
import sys
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_recovery_panels import R, gates

N = 64
STEPS = 6144


def microphone_frame(wave, xyz, canonical):
    """Use the same four physical channels in both arms, without source or label access."""
    wave, xyz = wave[:, :, :4], xyz[:, :4]
    xyz = xyz - xyz.mean(1, keepdims=True)
    angle = np.zeros(len(xyz))
    if canonical:
        # Anchor to the first physical channel. Angular ordering makes the remaining channels predictable.
        angle = np.arctan2(xyz[:, 0, 1], xyz[:, 0, 0])
        az = np.arctan2(xyz[:, :, 1], xyz[:, :, 0]) - angle[:, None]
        order = np.argsort(az % (2 * np.pi), axis=1)
        wave = np.take_along_axis(wave, order[:, None, :], axis=2)
        xyz = np.take_along_axis(xyz, order[:, :, None], axis=1)
        x, y = xyz[:, :, 0].copy(), xyz[:, :, 1].copy()
        c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
        xyz[:, :, 0], xyz[:, :, 1] = c * x + s * y, -s * x + c * y
    return wave, xyz, np.degrees(angle)


def frame_scores(logits, truth, offset):
    # Errors are invariant under rotating both prediction and reference. Histograms below use the model frame.
    return P.score(logits, (truth - offset + 180) % 360 - 180)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    ctx = R.build(R.SMALL)
    hp, g, init, rest, u = ctx
    record = P.record_function(g, rest, hp, u)
    f = R.make_fns(g, rest, hp, u)
    panels, _ = P.collect(ctx, 128)
    win, _ = P.windows()
    pool = R.load_pool(R.train_pool_files(25, 640))
    esc = R.load_esc({1, 2, 3, 4})
    tx = optax.adamw(1.0, **R.CFG["adamw"])
    initial = P.load_params(P.PARENT, init)
    arms = {k: (initial, tx.init(initial)) for k in ("native", "microphone_frame")}

    @jax.jit
    def update(state, w, xyz, lab, lr):
        x = u.get_mag_phase_features(w, hparams=hp)
        loss, grad = jax.value_and_grad(lambda p: f["losses_x"](p, x, xyz, lab)[0])(state[0])
        delta, m = tx.update(grad, state[1], state[0])
        return (optax.apply_updates(state[0], jax.tree.map(lambda v: v * lr, delta)), m), loss

    @jax.jit
    def direct(dry, dist):
        freq = jnp.fft.rfftfreq(R.NFFT, 1 / R.FS)
        h = jnp.exp(-2j * jnp.pi * freq[None, None, :] * dist[:, :, None] / 343) / (
            4 * jnp.pi * dist[:, :, None]
        )
        return jnp.fft.irfft(jnp.fft.rfft(dry, n=R.NFFT)[:, None, :] * h, n=R.NFFT)[
            :, :, R.LH - 1 : R.LH - 1 + 4000
        ].transpose(0, 2, 1)

    curves = []
    losses = {k: [] for k in arms}

    def measure(n):
        row = {"update": n, "arms": {}}
        for k, (p, _) in arms.items():
            result = {}
            for name, (w, xyz, _, truth) in panels.items():
                ww, xx, off = microphone_frame(w, xyz, k == "microphone_frame")
                # RIR panel truths refer to the full-array centroid. This is also the target during inference.
                result[name] = frame_scores(P.get_logits(record, p, ww, xx), truth, off)
            row["arms"][k] = dict(panels=result, loss=np.mean(losses[k]).item() if losses[k] else None)
            losses[k].clear()
        curves.append(row)
        P.dump("channel-curve.json", dict(steps=STEPS, batch=N, seed=43017, history=curves))
        print(
            n,
            [
                (
                    k,
                    round(v["panels"]["known_yaw"]["all_acc10"], 1),
                    round(v["panels"]["new_room4"]["all_acc10"], 1),
                )
                for k, v in row["arms"].items()
            ],
            flush=True,
        )

    measure(0)
    for i in range(STEPS):
        rng = np.random.default_rng([43017, i])
        amount = min(1.0, i / 3072)
        if i and i % 1024 == 0:
            pool = R.load_pool(R.train_pool_files(25 + i // 1024, 640))
        room = rng.random() < 0.1 + 0.65 * amount
        if room:
            b = R.assemble(rng, 4, N, win, pool, esc if i >= 5120 else None, label_rir_support=True)
            w = np.asarray(f["wave"](R.to_device(b)))
            xyz = b["mics"]
            truth = b["truth"][:, 0]
            lab = b["lab"]
        else:
            square = gates._gate3d_microphones(None, N, 4, geometry_rng=rng, continuous=True)
            # Keep a quarter of free-field examples in the originally learned array family throughout.
            progress = amount * rng.uniform(0, 1, (N, 1, 1))
            progress[::4] = 0
            xyz = square + progress * gates._gate3d_microphones(rng, N, 4)
            dry, dist, _, lab, truth = gates._gate3d_source_scene(
                rng, xyz, pool, R.grids(), label_empty_context=True
            )
            w = np.asarray(direct(dry, dist)).copy()
            w[::17] = 0
            lab[::17] = (37, 17, 12)
            truth[::17] = np.nan
            # Rewire a growing fraction of examples; keep waveform channels and microphone positions paired.
            order = np.argsort(rng.random((N, 4)), axis=1)
            order[rng.random(N) > amount] = np.arange(4)
            w = np.take_along_axis(w, order[:, None, :], axis=2)
            xyz = np.take_along_axis(xyz, order[:, :, None], axis=1)
        for k, state in arms.items():
            ww, xx, off = microphone_frame(w, xyz, k == "microphone_frame")
            target = lab.copy()
            active = np.isfinite(truth)
            angle = (truth[active] - off[active] + 180) % 360 - 180
            target[active, 0] = np.abs(angle[:, None] - R.grids()[0]).argmin(1)
            arms[k], loss = update(
                state, ww, R.mpe_batch(xx).astype("f4"), target, np.float32(2e-5 if i < 5120 else 1e-5)
            )
            losses[k].append(float(loss))
            assert np.isfinite(losses[k][-1])
        n = i + 1
        if n in (16, 64, 128) or n % 256 == 0:
            measure(n)
        if n in (5120, STEPS):
            for k, (params, _) in arms.items():
                R.tree_save(out / f"{k}-curriculum-{n}.npz", params)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("output", type=Path)
    run(arg.parse_args().output)
