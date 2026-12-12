"""Attribute the historical Adam update to task gradients in each shared layer."""

from pathlib import Path
import sys
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_reference import save, R
from phase_transition_objective import P, old, panels


def dot(a, b):
    return sum(jnp.vdot(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def cos(a, b):
    n = optax.global_norm(a) * optax.global_norm(b)
    return float(dot(a, b) / n) if float(n) > 0 else None


def run():
    scope, template = old.p.native.setup()
    ctx = R.build(R.SMALL)
    hp, g, _, rest, u = ctx
    initial = R.tree_load(P.PARENT, template)
    f = R.make_fns(g, rest, hp, u)
    win = R.Window()
    win.set([371, 372, 373, 374], wait=False)
    pool = R.load_pool(R.train_pool_files(0, 96), threads=1)
    corp = {c: old.corpus(c, old.PANELS["train"] + c, win, pool, f["features"]) for c in (4, 7)}
    held = panels(ctx)
    wave, xyz, yl, t = held["known_yaw"]
    hx = u.get_mag_phase_features(wave, hparams=hp)
    hm = R.mpe_batch(xyz).astype("f4")

    def parts(w, x, m, y):
        _, aux = f["losses_x"](w, x, m, y)
        return jnp.stack([aux[0].mean(), aux[1].mean(), 0.5 * aux[2].mean()])

    @jax.jit
    def grads(w, x, m, y):
        val, back = jax.vjp(lambda p: parts(p, x, m, y), w)
        return val, [back(a)[0] for a in jnp.eye(3)]

    @jax.jit
    def cls_derivatives(w, x, m, y):
        network = nnx.merge(g, w, rest)
        trace = {}
        R.forward_logits(network, x, m, stages=trace)

        def objective(final_cls):
            h = nnx.relu(network.dense_2(nnx.relu(network.dense_1(final_cls))))
            logits = (network.dense_azimuth(h), network.dense_elevation(h), network.dense_dist(h))
            return jnp.stack(
                [
                    scale * optax.softmax_cross_entropy_with_integer_labels(z, y[:, i]).mean()
                    for i, (scale, z) in enumerate(zip((1.0, 1.0, 0.5), logits))
                ]
            )

        val, back = jax.vjp(objective, trace["block1"])
        return val, [back(a)[0] for a in jnp.eye(3)]

    def known(w):
        a = R.forward_logits(nnx.merge(g, w, rest), hx, hm)[0]
        return optax.softmax_cross_entropy_with_integer_labels(a, yl[:, 0]).mean()

    knowngrad = jax.jit(jax.value_and_grad(known))
    knownloss = jax.jit(known)

    def group(w):
        shared = {
            k: v for k, v in w.items() if k not in ("dense_azimuth", "dense_elevation", "dense_dist")
        }
        return dict(
            shared=shared,
            projection=w["proj_layer"],
            blk1=w["transformer_block_list"][0],
            blk2=w["transformer_block_list"][1],
            cls=w["cls_tokens"],
            mlp=(w["dense_1"], w["dense_2"]),
            **{k: w[k] for k in ("dense_azimuth", "dense_elevation", "dense_dist")},
        )

    @jax.jit
    def change(st, x, m, y, kind):
        _, (a, e, d) = grads(st[0], x, m, y)
        shared = group(a)["shared"]
        norm = dot(shared, shared)

        def adjusted(v):
            s = group(v)["shared"]
            proj = jnp.minimum(0.0, dot(s, shared) / jnp.maximum(norm, 1e-15))
            scale = jnp.minimum(1.0, jnp.sqrt(norm / jnp.maximum(dot(s, s), 1e-15)))
            return jax.tree.map_with_path(
                lambda path, z, az: jnp.where(
                    (kind == 3)
                    & (path[0].key not in ("dense_azimuth", "dense_elevation", "dense_dist")),
                    scale * (z - proj * az),
                    z,
                ),
                v,
                a,
            )

        e, d = adjusted(e), adjusted(d)
        update = jax.tree.map(
            lambda az, el, di: az + jnp.where(kind != 2, el, 0.0) + jnp.where(kind != 1, di, 0.0),
            a,
            e,
            d,
        )
        delta, om = scope["tx"].update(update, st[1], st[0])
        return (optax.apply_updates(st[0], delta), om), delta

    states = {k: initial for k in ("all", "az_el", "az_dist", "normalized_projected")}
    rng = np.random.default_rng(171629)
    order = {c: rng.permutation(256).reshape(-1, 16) for c in (4, 7)}
    out = {}
    history = []
    record = P.record_function(g, rest, hp, u)
    for n in range(32):
        c = (4, 7)[n % 2]
        b = corp[c]
        ids = order[c][n // 2]
        x, m, y = [b[k][ids] for k in ("features", "mpe", "lab")]
        if n < 2:
            before = states["all"][0]
            value, task = grads(before, x, m, y)
            groups = [group(z) for z in task]
            cls_values, cls_grads = cls_derivatives(before, x, m, y)
            np.testing.assert_allclose(value, cls_values, rtol=1e-4, atol=1e-5)
            for entry, grad in zip(groups, cls_grads):
                entry["cls_representation"] = grad
            hold, hg = knowngrad(before)
            _, delta = change(states["all"], x, m, y, 0)
            out[str(98657 + n)] = dict(
                loss=value.tolist(),
                groups={
                    k: dict(
                        norms=[float(optax.global_norm(v[k])) for v in groups],
                        cos_az_el=cos(groups[0][k], groups[1][k]),
                        cos_az_dist=cos(groups[0][k], groups[2][k]),
                        cos_el_dist=cos(groups[1][k], groups[2][k]),
                    )
                    for k in groups[0]
                },
                adam_training_az_dot=float(dot(task[0], delta)),
                adam_known_az_dot=float(dot(hg, delta)),
                known_az_ce_before=float(hold),
                known_az_ce_after=float(knownloss(optax.apply_updates(before, delta))),
            )
        for i, (k, state) in enumerate(states.items()):
            states[k], _ = change(state, x, m, y, i)
        if n + 1 in (1, 2, 4, 8, 16, 32):
            row = {"step": 98657 + n}
            for k, state in states.items():
                row[k] = {
                    name: P.score(P.get_logits(record, state[0], w, xx), t)["all_acc10"]
                    for name, (w, xx, _, t) in held.items()
                    if name in ("known_yaw", "new_room4")
                }
            history.append(row)
    save("task-gradients.json", dict(updates=out, interventions=history))


if __name__ == "__main__":
    run()
