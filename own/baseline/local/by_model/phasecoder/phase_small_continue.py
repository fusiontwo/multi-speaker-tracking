"""Fixed-endpoint independent Small continuation using real speech, room responses and fresh crops."""

import argparse
import hashlib
import fcntl
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

BASE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE / "local/recipes"))
import phasecoder_1p5m_retrain_20261202 as R  # noqa: E402

CLEAN, NOISY, BLOCK = 8192, 367, 256
PARENT = "1d1e58ea0d7836bcc196a107169fb089c91798305247600bb58982801b502714"


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def train(out, observe=None):
    out.mkdir(parents=True, exist_ok=True)
    root = R.OUT / "sprint-finite-clean/redrawn-99168.npz"
    if not root.is_file():
        root = BASE / "local/by_model/phasecoder/training_runs/recovery-20261211/redrawn-99168.npz"
    assert sha(root) == PARENT and jax.default_backend() == "gpu"
    hp, graph, params, rest, utils = R.build(R.SMALL)
    fns = R.make_fns(graph, rest, hp, utils)
    _, _, official, _ = R.import_official()
    R.check_mpe(official)
    tx = optax.adamw(lambda i: jnp.ones((), jnp.float32), **R.CFG["adamw"])
    template = (params, tx.init(params))
    shards = sorted(int(p.stem.split("-")[-1]) for p in R.RING.glob("shard-*.npz"))
    win = R.Window()
    win.set(shards, wait=False)
    esc = R.load_esc({1, 2, 3, 4})
    val = R.Window()
    val.shards = {0: R.load_shard(R.VALBANK)}
    val.keys, val.counts = [0], [len(val.shards[0]["length"])]
    dev_files = R.val_pool_files(128)
    dev = R.load_pool(dev_files)
    val_batches = []
    for c in range(3, 9):
        b = R.assemble(np.random.default_rng(82800 + c), c, 128, val, dev, label_rir_support=True)
        val_batches.append(
            (fns["features"](R.to_device(b)), jnp.asarray(b["mpe"]), jnp.asarray(b["lab"]))
        )

    @jax.jit
    def update(state, grads, lr):
        delta, moments = tx.update(grads, state[1], state[0])
        return optax.apply_updates(state[0], jax.tree.map(lambda d: d * lr, delta)), moments

    @jax.jit
    def validation(p, x, m, labels):
        loss, parts = fns["losses_x"](p, x, m, labels)
        return loss, jnp.mean(jnp.argmax(parts[3], axis=1) == labels[:, 0])

    state_path = out / "training.json"
    if state_path.exists():
        report = json.loads(state_path.read_bytes())
        start = report["step"]
        statefile = out / report["checkpoint"]
        assert sha(statefile) == report["checkpoint_sha256"]
        state = R.tree_load(statefile, template)
    else:
        state = R.tree_load(root, template)
        start = 0
        report = dict(
            parent_sha256=PARENT,
            parent_steps=99168,
            clean_updates=CLEAN,
            noisy_updates=NOISY,
            batch=512,
            accumulation=4,
            microbatch=128,
            seed=20261211,
            layout=R.MIC_LAYOUT,
            room_shards={str(k): sha(R.shard_path(k)) for k in shards},
            heldout_room_sha256=sha(R.VALBANK),
            backend=str(jax.devices()[0]),
            validation_examples=768,
            history=[],
            speech_pools={},
            training="Independent continuation. No evaluation-set selection. Fresh train-clean-100 crops, existing training rooms, retained Adam moments, energy-support labels, and ESC-50 folds 1-4 in stage two.",
        )
    grad_sum = jax.jit(lambda a, b: jax.tree.map(jnp.add, a, b))
    mean_grad = jax.jit(lambda g: jax.tree.map(lambda v: v * 0.25, g))
    losses = []
    started = time.monotonic()
    pool_idx = None
    for step in range(start, CLEAN + NOISY):
        k = step // 512
        if k != pool_idx:
            files = R.train_pool_files(k, 512)
            assert not (
                {p.parent.parent.name for p in files} & {p.parent.parent.name for p in dev_files}
            )
            pool = R.load_pool(files)
            pool_idx = k
            report["speech_pools"][str(k)] = hashlib.sha256(
                "\n".join(str(p.relative_to(R.LIBRI)) for p in files).encode()
            ).hexdigest()
        rng = np.random.default_rng([20261211, step])
        noisy = step >= CLEAN
        lr = (
            (1e-5 * (1 - 0.1 * (step - CLEAN) / NOISY))
            if noisy
            else (1e-5 + 4.5e-5 * (1 + np.cos(np.pi * step / CLEAN)))
        )
        g = None
        for _ in range(4):
            b = R.assemble(
                rng,
                int(rng.integers(3, 9)),
                128,
                win,
                pool,
                esc if noisy else None,
                label_rir_support=True,
            )
            loss, part = fns["grad_step"](state[0], R.to_device(b))
            losses.append(float(loss))
            g = part if g is None else grad_sum(g, part)
        state = update(state, mean_grad(g), np.float32(lr))
        n = step + 1
        if observe is not None:
            observe(n, state[0])
        if n % BLOCK == 0 or n == CLEAN + NOISY:
            vs = np.array([validation(state[0], *b) for b in val_batches])
            assert np.isfinite(vs).all() and np.isfinite(losses).all()
            report["history"].append(
                dict(
                    step=n,
                    stage="noisy" if noisy else "clean",
                    loss=float(np.mean(losses)),
                    validation_loss=float(vs[:, 0].mean()),
                    validation_exact_class_pct=float(100 * vs[:, 1].mean()),
                    lr=lr,
                )
            )
            losses.clear()
            name = "resume-" + str((n // BLOCK) % 2) + ".npz" if n != CLEAN + NOISY else "final-adam.npz"
            ck = out / name
            R.tree_save(ck, state)
            report.update(step=n, checkpoint=name, checkpoint_sha256=sha(ck))
            save(state_path, report)
            print(n, report["history"][-1], round(time.monotonic() - started), flush=True)
    final = out / "small-107727.npz"
    R.tree_save(final, state[0])
    report.update(parameters_sha256=sha(final), parameters=1533253)
    save(state_path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train(output)
