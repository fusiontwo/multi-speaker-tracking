"""Intervene only on distractor-only waveforms in the original 367-update stage."""

import argparse
import sys
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_recovery_panels import R
from phase_collapse_probe import derivatives


def run(parent, output):
    output.mkdir(exist_ok=True, parents=True)
    ctx = R.build(R.SMALL)
    hp, graph, init, rest, u = ctx
    val, _ = P.collect(ctx, 128)
    win, _ = P.windows()
    pool = R.load_pool(R.train_pool_files(16, 512))
    esc = R.load_esc({1, 2, 3, 4})
    f = R.make_fns(graph, rest, hp, u)
    record = P.record_function(graph, rest, hp, u)
    tx = optax.adamw(lambda i: jnp.ones((), jnp.float32), **R.CFG["adamw"])
    initial = R.tree_load(parent, (init, tx.init(init)))
    assert int(initial[1][0].count) == 107360
    states = dict(original=initial, zero_distractor_when_no_target=initial)

    @jax.jit
    def grad(p, wave, geo, labels):
        x = u.get_mag_phase_features(wave, hparams=hp)
        return jax.value_and_grad(lambda a: f["losses_x"](a, x, geo, labels)[0])(p)

    @jax.jit
    def update(state, g, lr):
        p, m = state
        delta, m = tx.update(jax.tree.map(lambda v: v * 0.25, g), m, p)
        return optax.apply_updates(p, jax.tree.map(lambda v: v * lr, delta)), m

    mixstats = dict(total=0, no_target=0, no_target_nonzero=0, active_zero=0)
    hist = []
    diag = {}
    final = P.load_params(P.FINAL, init)

    def eval_step(n):
        row = {"step": 107360 + n, "arms": {}}
        for arm, (p, _) in states.items():
            row["arms"][arm] = {}
            for k in ("training", "new_room4", "new_room7"):
                w, xyz, _, truth = val[k]
                az = P.get_logits(record, p, w, xyz)
                row["arms"][arm][k] = P.score(az, truth)
        hist.append(row)
        P.dump(
            "noisy-intervention.json",
            dict(parent_sha256=P.sha(parent), rows=hist, mix=mixstats, gradients=diag),
        )

    dense = []

    def measure_direction(n):
        wave, coords, _, truth = val["new_room4"]
        active = np.isfinite(truth)
        rows = {}
        for name, (weights, _) in states.items():
            logit = P.get_logits(record, weights, wave, coords)[active]
            counts = np.bincount(logit[:, :37].argmax(1), minlength=37)
            rows[name] = dict(
                active=len(logit),
                no_source=int((logit.argmax(1) == 37).sum()),
                minus20=int(counts[16]),
                modal_class=int(counts.argmax()),
                modal_count=int(counts.max()),
            )
        dense.append(dict(step=107360 + n, arms=rows))

    eval_step(0)
    measure_direction(0)
    for i in range(367):
        rng = np.random.default_rng([20261211, 8192 + i])
        grads = {k: None for k in states}
        for micro in range(4):
            c = int(rng.integers(3, 9))
            b = R.assemble(rng, c, 128, win, pool, esc, label_rir_support=True)
            wave = f["wave"](R.to_device(b))
            s = b["keep_s"].astype(bool)
            nonzero = np.asarray(jnp.any(wave != 0, axis=(1, 2)))
            mixstats["total"] += len(s)
            mixstats["no_target"] += int((~s).sum())
            mixstats["no_target_nonzero"] += int((~s & nonzero).sum())
            mixstats["active_zero"] += int((s & ~nonzero).sum())
            if i == 0 and micro == 0:
                panel = (np.asarray(wave), b["mics"], b["lab"], b["truth"][:, 0])
                for name, w in [("clean", initial[0]), ("final", final)]:
                    diag[name] = derivatives(w, graph, rest, hp, u, panel)
            for arm, saved in states.items():
                mixed = wave if arm == "original" else wave * b["keep_s"][:, None, None]
                loss, g = grad(saved[0], mixed, b["mpe"], b["lab"])
                grads[arm] = g if grads[arm] is None else jax.tree.map(jnp.add, grads[arm], g)
        lr = np.float32(1e-5 * (1 - 0.1 * i / 367))
        states = {k: update(v, grads[k], lr) for k, v in states.items()}
        n = i + 1
        measure_direction(n)
        if n in (1, 8) or n % 32 == 0 or n == 367:
            eval_step(n)
            print(
                n,
                [(k, round(v["new_room4"]["coverage"], 1)) for k, v in hist[-1]["arms"].items()],
                flush=True,
            )
    for arm, (p, _) in states.items():
        R.tree_save(output / (arm + "-noisy-endpoint.npz"), p)
    P.dump(
        "noisy-steps.json",
        dict(
            rows=dense,
            retained_sha256=P.sha(P.FINAL),
            replay_sha256=P.sha(output / "original-noisy-endpoint.npz"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.parent, args.output)
