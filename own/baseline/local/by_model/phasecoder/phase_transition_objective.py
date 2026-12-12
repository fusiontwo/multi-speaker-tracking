"""Separate the three head gradients at the first exact domain-transition updates."""

import json
import sys
from pathlib import Path
import jax
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_recovery_panels import R
from phase_recovery_trace import panels

sys.path.insert(0, str(P.BASE / "audit/sprint-20261208"))
import phase_fixed_clips as old


def run():
    scope, template = old.p.native.setup()
    ctx = R.build(R.SMALL)
    hp, graph, _, rest, u = ctx
    f = R.make_fns(graph, rest, hp, u)
    record = P.record_function(graph, rest, hp, u)
    win = R.Window()
    win.set([371, 372, 373, 374], wait=False)
    pool = R.load_pool(R.train_pool_files(0, 96), threads=1)
    corpus = {c: old.corpus(c, old.PANELS["train"] + c, win, pool, f["features"]) for c in (4, 7)}
    held = panels(ctx)
    initial = R.tree_load(P.PARENT, template)
    states = {k: initial for k in ("azimuth_only", "elevation_distance_only", "all_heads")}
    import jax.numpy as jnp

    @jax.jit
    def change(state, x, m, lab, mask):
        def parts(p):
            _, aux = f["losses_x"](p, x, m, lab)
            return jnp.stack([aux[0].mean(), aux[1].mean(), 0.5 * aux[2].mean()])

        terms, vjp = jax.vjp(parts, state[0])
        grad = vjp(mask)[0]
        delta, moment = scope["tx"].update(grad, state[1], state[0])
        return (optax.apply_updates(state[0], delta), moment), terms

    masks = {
        "azimuth_only": [1.0, 0.0, 0.0],
        "elevation_distance_only": [0.0, 1.0, 1.0],
        "all_heads": [1.0, 1.0, 1.0],
    }

    def evaluate(n):
        row = {"step": 98656 + n, "arms": {}}
        for key, (params, _) in states.items():
            row["arms"][key] = {}
            for tag in ("known_yaw", "new_room4", "new_array"):
                w, xyz, _, t = held[tag]
                row["arms"][key][tag] = P.score(P.get_logits(record, params, w, xyz), t)
        results.append(row)

    shuffle = np.random.default_rng(171629)
    rotation = np.random.default_rng(137841)
    results = []
    norms = {}
    evaluate(0)
    for epoch in range(2):
        order = {c: shuffle.permutation(256).reshape(-1, 16) for c in (4, 7)}
        for i in range(16):
            for col, c in enumerate((4, 7)):
                n = epoch * 32 + i * 2 + col + 1
                ids = order[c][i]
                b = corpus[c]
                x = b["features"][ids]
                m, y = old.rotated(b, ids, rotation) if epoch else (b["mpe"][ids], b["lab"][ids])
                if n in (1, 2):

                    def three(p):
                        _, a = f["losses_x"](p, x, m, y)
                        return jnp.stack([a[0].mean(), a[1].mean(), 0.5 * a[2].mean()])

                    _, back = jax.vjp(three, states["all_heads"][0])
                    gradients = [back(mask)[0] for mask in jnp.eye(3)]
                    norms[str(n)] = [float(optax.global_norm(v)) for v in gradients]
                for key, state in states.items():
                    states[key], _ = change(state, x, m, y, jnp.array(masks[key]))
                if n in (1, 2, 4, 8, 16, 32, 64):
                    evaluate(n)
    reference = {
        r["step"]: r["panels"]["known_yaw"]["accuracy"]
        for r in json.loads((P.OUT / "timeline-early.json").read_bytes())["rows"]
    }
    diff = max(
        abs(r["arms"]["all_heads"]["known_yaw"]["all_acc10"] - reference[r["step"]]) for r in results
    )
    P.dump(
        "transition-objective.json",
        dict(
            rows=results,
            weighted_gradient_norms=norms,
            max_control_acc_difference_pp=diff,
            all_arms="Same initial Adam state and samples. Mask one or two head losses. Adam momentum and decay remain active.",
        ),
    )


if __name__ == "__main__":
    run()
