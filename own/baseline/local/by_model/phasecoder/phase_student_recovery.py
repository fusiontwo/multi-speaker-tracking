"""Matched native Small training from yaw or compressed release, with and without teacher targets."""

import argparse
import sys
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_recovery_panels as P
from phase_recovery_panels import R

BATCH = 64
CLEAN = 4096
NOISY = 1024


def compress(small, large):
    # Historical deterministic first/last-block transfer, independent of downstream scores.
    orig = flatten_dict(nnx.to_pure_dict(large))
    target = flatten_dict(nnx.to_pure_dict(small))
    blocks = sorted(large["transformer_block_list"])
    chosen = (blocks[0], blocks[-1])
    heads = {}
    for block in chosen:
        a = orig["transformer_block_list", block, "attention", "out", "kernel"]
        heads[block] = np.sort(
            np.argsort(np.linalg.norm(np.asarray(a).reshape(a.shape[0], -1), axis=1))[-2:]
        )
    for key, shape in target.items():
        path = key
        if key[0] == "transformer_block_list":
            path = (key[0], chosen[key[1]], *key[2:])
        value = orig[path]
        if value.shape != shape.shape:
            axis = 1 if key[-1] == "kernel" and key[-2] != "out" else 0
            value = jnp.take(value, jnp.array(heads[path[1]]), axis=axis)
        assert value.shape == shape.shape
        target[key] = value
    result = jax.tree.map(lambda x: x, small)
    nnx.replace_by_pure_dict(result, unflatten_dict(target))
    return result


def train(out):
    out.mkdir(parents=True, exist_ok=True)
    ctx = R.build(R.SMALL)
    hp, graph, init, rest, u = ctx
    data, _ = P.collect(ctx, 128)
    train_win, _ = P.windows()
    pool = R.load_pool(R.train_pool_files(8, 640))
    esc = R.load_esc({1, 2, 3, 4})
    fns = R.make_fns(graph, rest, hp, u)
    record = P.record_function(graph, rest, hp, u)
    cu, mh, _, _ = R.import_official()
    big = mh.HParams()
    g6, p6, r6 = nnx.split(cu.load_model(checkpoint_path=R.tb.CKPT, hparams=big), nnx.Param, ...)
    tx = optax.adamw(1.0, **R.CFG["adamw"])
    compact = compress(init, p6)
    weights = {
        "yaw_ce": P.load_params(P.PARENT, init),
        "compact_ce": compact,
        "compact_distill": compact,
    }
    moments = {k: tx.init(p) for k, p in weights.items()}

    @jax.jit
    def features_targets(wave, geo):
        x = u.get_mag_phase_features(wave, hparams=hp)
        az, di, el, latent = R.forward_logits(nnx.merge(g6, p6, r6), x, geo)
        return x, (az, di, el, latent)

    @jax.jit
    def update(p, mom, x, geo, lab, t, lr, kd):
        def loss(w):
            az, di, el, h = R.forward_logits(nnx.merge(graph, w, rest), x, geo)
            outputs = (az, di, el)
            factors = (1, 0.5, 1)
            cols = (0, 2, 1)
            cel = sum(
                scale * optax.softmax_cross_entropy_with_integer_labels(v, lab[:, idx]).mean()
                for v, idx, scale in zip(outputs, cols, factors)
            )
            temperature = 2.0
            kl = sum(
                scale
                * optax.kl_divergence(
                    jax.nn.log_softmax(v / temperature), jax.nn.softmax(tt / temperature)
                ).mean()
                * temperature**2
                for scale, v, tt in zip(factors, outputs, t[:3])
            )
            align = optax.cosine_distance(h, t[3], epsilon=1e-6).mean()
            return cel + kd * (kl + align)

        val, gr = jax.value_and_grad(loss)(p)
        delta, mom = tx.update(gr, mom, p)
        p = optax.apply_updates(p, jax.tree.map(lambda d: d * lr, delta))
        return p, mom, val

    hist = []
    losses = {k: [] for k in weights}

    def measure(n):
        row = {"update": n, "arms": {}}
        for k, p in weights.items():
            cuts = {}
            for panel, (w, xyz, _, truth) in data.items():
                cuts[panel] = P.score(P.get_logits(record, p, w, xyz), truth)
            row["arms"][k] = dict(panels=cuts, loss=float(np.mean(losses[k])) if losses[k] else None)
            losses[k].clear()
        hist.append(row)
        P.dump(
            "training-curve.json",
            dict(
                batch=BATCH,
                clean=CLEAN,
                noisy=NOISY,
                seed=164385,
                history=hist,
                training_speech="train-clean-100",
                teacher_checkpoint="public 6M; compact and distilled are research initializations",
                optimizers="fresh AdamW for each matched arm",
                validation="fixed held speakers and rooms; no real-world benchmark selection",
            ),
        )
        print(
            n,
            [
                (
                    k,
                    round(v["panels"]["new_room4"]["all_acc10"], 1),
                    round(v["panels"]["new_room4"]["coverage"], 1),
                )
                for k, v in row["arms"].items()
            ],
            flush=True,
        )

    measure(0)
    for i in range(CLEAN + NOISY):
        rng = np.random.default_rng([164385, i])
        c = int(rng.integers(3, 9))
        if i and i % 512 == 0:
            pool = R.load_pool(R.train_pool_files(8 + i // 512, 640))
        batch = R.assemble(
            rng, c, BATCH, train_win, pool, esc if i >= CLEAN else None, label_rir_support=True
        )
        geo = jnp.asarray(batch["mpe"])
        lab = jnp.asarray(batch["lab"])
        x, teacher = features_targets(fns["wave"](R.to_device(batch)), geo)
        lr = np.float32((1e-5 + 4.5e-5 * (1 + np.cos(np.pi * i / CLEAN))) if i < CLEAN else 1e-5)
        for k in weights:
            weights[k], moments[k], value = update(
                weights[k], moments[k], x, geo, lab, teacher, lr, np.float32(k == "compact_distill")
            )
            losses[k].append(float(value))
            assert np.isfinite(losses[k][-1])
        n = i + 1
        if n in (16, 64, 128) or n % 256 == 0:
            measure(n)
        if n in (CLEAN, CLEAN + NOISY):
            for k, p in weights.items():
                R.tree_save(out / f"{k}-{n}.npz", p)
    P.dump("training-endpoints.json", {k: P.sha(out / f"{k}-{CLEAN + NOISY}.npz") for k in weights})


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("output", type=Path)
    train(arg.parse_args().output)
