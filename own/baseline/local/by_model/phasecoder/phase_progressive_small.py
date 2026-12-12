"""Supervised transfer into the native Small by continuously removing frozen release components."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_array_transfer import OUT as ARRAY, Speech, draw
from phase_fixed_fit import RUN, R, resources
from phase_factorial import measure
from phase_pipeline_subset import make_bank
from phase_pipeline_train import independent_rooms, measured_gpu, PLAN
from phase_reference import public
from phase_rsl_public import CHECKPOINT, digest_roster
from phase_scratch import functions
from phase_student_recovery import compress
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict

OUT = RUN / "progressive-small"
NATIVE_FROM = 4096
MICRO = 8


def bridge(small, release):
    """The optimizer owns only the Small tree. The extra heads and blocks remain constant."""
    g, large, rest = nnx.split(release, nnx.Param, ...)
    full = flatten_dict(nnx.to_pure_dict(large))
    heads = {}
    for index in (0, 4):
        kernel = np.asarray(full["transformer_block_list", index, "attention", "out", "kernel"])
        heads[index] = np.sort(np.argsort(np.linalg.norm(kernel.reshape(4, -1), axis=1))[-2:])

    def forward(params, x, m, keep):
        merged = full.copy()
        for key, value in flatten_dict(nnx.to_pure_dict(params)).items():
            dst = key
            if key[0] == "transformer_block_list":
                idx = (0, 4)[key[1]]
                dst = (key[0], idx, *key[2:])
                if value.shape != full[dst].shape:
                    axis = 1 if key[-1] == "kernel" and key[-2] != "out" else 0
                    base = full[dst]
                    if key[-2:] == ("out", "kernel"):
                        base = keep[0] * base
                    selection = [slice(None)] * base.ndim
                    selection[axis] = heads[idx]
                    value = base.at[tuple(selection)].set(value)
            merged[dst] = value
        state = jax.tree.map(lambda a: a, large)
        nnx.replace_by_pure_dict(state, unflatten_dict(merged))
        model = nnx.merge(g, state, rest)
        blocks = []
        gates = {2: keep[1], 1: keep[2], 3: keep[3]}
        for idx, block in enumerate(model.transformer_block_list):
            if idx not in gates:
                blocks.append(block)
            else:

                def blend(x, block=block, amount=gates[idx]):
                    return (1 - amount) * x + amount * block(x)

                blocks.append(blend)
        fields = (
            "proj_layer",
            "cls_tokens",
            "num_cls_tokens",
            "embedding_dim",
            "sin_embedding_layer_frames",
            "sin_embeddings",
            "dense_1",
            "dense_2",
            "dense_azimuth",
            "dense_dist",
            "dense_elevation",
        )
        net = SimpleNamespace(**{k: getattr(model, k) for k in fields}, transformer_block_list=blocks)
        az, dist, el, _ = R.forward_logits(net, x, m)
        return az, el, dist

    return compress(small, large), forward, {str(i): v.tolist() for i, v in heads.items()}


def retention(step):
    progress = np.clip(step / 1024 - np.arange(4), 0, 1)
    return ((1 + np.cos(np.pi * progress)) / 2).astype("f4")


def train(until):
    jax.config.update("jax_default_matmul_precision", "highest")
    resources("gpu", start=True)
    assert jax.default_backend() == "gpu"
    OUT.mkdir(exist_ok=True)
    ctx = public()
    hp, g, small, rest, u = ctx
    pred, native_grad, apply, tx = functions(ctx, "reference")
    cu, mh, _, _ = R.import_official()
    source = Path(R.tb.CKPT)
    # The schema overlay can use directory symlinks. Verify against the original byte roster.
    original = RUN.parents[1] / "models/phasecoder/source/checkpoints/v1"
    expected = {
        str(p.relative_to(original)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in original.rglob("*")
        if p.is_file() and p.name != "_METADATA"
    }
    if digest_roster(expected) != CHECKPOINT or any(
        hashlib.sha256((source / k).read_bytes()).hexdigest() != v for k, v in expected.items()
    ):
        raise ValueError("Release bytes differ")
    release = cu.load_model(checkpoint_path=source, hparams=mh.HParams())
    weights, forward, heads = bridge(small, release)
    teacher_g, teacher_p, teacher_r = nnx.split(release, nnx.Param, ...)

    @jax.jit
    def teacher(x, m):
        model = nnx.merge(teacher_g, teacher_p, teacher_r)
        a, d, e, _ = R.forward_logits(model, x, m)
        return a, e, d

    gated = jax.jit(forward)

    @jax.jit
    def grad(p, x, m, y, keep):
        def loss(params):
            logits = forward(params, x, m, keep)
            parts = [
                optax.softmax_cross_entropy_with_integer_labels(z, y[:, i]).mean()
                for i, z in enumerate(logits)
            ]
            return parts[0] + parts[1] + 0.5 * parts[2]

        return jax.value_and_grad(loss)(p)

    features = jax.jit(lambda w: u.get_mag_phase_features(w, hparams=hp))
    render = R.make_fns(g, rest, hp, u)["wave"]
    win = R.Window()
    win.keys = [0]
    win.shards = {0: R.load_shard(ARRAY / "calibrated.npz")}
    win.counts = [len(win.shards[0]["room"])]
    speech = Speech()
    state = OUT / "resume.npz"
    step = 0
    elapsed = 0.0
    mom = tx.init(weights)
    if state.exists():
        weights, mom, n, t = R.tree_load(state, (weights, mom, np.int32(0), np.float32(0)))
        step, elapsed = int(n), float(t)
    bank, _ = make_bank()
    bank.update(independent_rooms(render))
    panels = {}
    for k, (w, c, y, t) in bank.items():
        panels[k] = (
            np.concatenate([np.asarray(features(q)) for q in np.split(w, len(w) // MICRO)]),
            R.mpe_batch(c).astype("f4"),
            y,
            t,
        )
    del bank
    empty = jnp.zeros((MICRO, 1))

    def check(source_logits, reference):
        worst = max(float(np.max(np.abs(a - b))) for a, b in zip(source_logits, reference))
        if worst > 0.003:
            raise ValueError(f"Endpoint logit parity error {worst}")
        return worst

    x, m = tuple(v[:MICRO] for v in panels["train"][:2])
    if not step:
        original_error = check(gated(weights, x, m, retention(0)), teacher(x, m))
        compact_error = check(gated(weights, x, m, retention(NATIVE_FROM)), pred(weights, x, m, empty))
        R.write_json(
            OUT / "config.json",
            dict(
                release_sha256=CHECKPOINT,
                heads=heads,
                gate_order=["extra heads", "block 2", "block 1", "block 3"],
                optimizer_parameters=sum(a.size for a in jax.tree.leaves(weights)),
                stage_updates=1024,
                batch=16,
                micro=MICRO,
                objective="azimuth CE + elevation CE + 0.5 distance CE; physical labels",
                lr=PLAN,
                release_logit_error=original_error,
                small_logit_error=compact_error,
                train_files=speech.names,
                rir_sha256=json.loads((ARRAY / "rooms.json").read_text())["sha256"],
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ),
        )
    elif (
        json.loads((OUT / "config.json").read_text())["code_sha256"]
        != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ):
        raise RuntimeError("Saved run code differs")

    def evaluate(keep):
        rows = {}
        for k, (x, m, y, t) in panels.items():
            outputs = [
                pred(weights, a, b, empty) if np.max(keep) == 0 else gated(weights, a, b, keep)
                for a, b in zip(np.split(x, len(y) // MICRO), np.split(m, len(y) // MICRO))
            ]
            logits = list(map(np.concatenate, zip(*outputs)))
            rows[k] = measure(logits, y, t)
        return rows

    if step == 0:
        R.write_json(
            OUT / "initial.json",
            dict(release=evaluate(retention(0)), compact=evaluate(retention(NATIVE_FROM))),
        )
    mean = jax.jit(lambda a, b: jax.tree.map(lambda v, w: (v + w) * 0.5, a, b))
    losses = []
    records = []
    start = time.monotonic()
    while step < until:
        if step % 8 == 0:
            resources("gpu")
        rng = np.random.default_rng([71931, step])
        if step % 2:
            channels = int(rng.integers(3, 9))
            dry, crops = speech.draw(rng, R.LH - 1)
            b = R.assemble(
                rng,
                channels,
                16,
                win,
                list(dry),
                None,
                fixed_layout=True,
                aligned_contexts=True,
                label_rir_support=True,
                provenance=True,
            )
            wave = render({k: b[k] for k in ("spc", "rir", "keep_s")})
            y, m = b["lab"], b["mpe"]
            ids = b["entry_index"]
            kind = 3
        else:
            wave, xyz, y, crops, ids, kind = draw(speech, win, render, step + 50000, 0)
            m = R.mpe_batch(xyz).astype("f4")
            channels = 6
        records.append(np.column_stack((crops, ids, np.full(16, kind), np.full(16, channels), y[:, 0])))
        x = features(wave)
        keep = retention(step)
        batch_grad = []
        for i in (0, MICRO):
            if step < NATIVE_FROM:
                loss, h = grad(weights, x[i : i + MICRO], m[i : i + MICRO], y[i : i + MICRO], keep)
            else:
                loss, h = native_grad(
                    weights, x[i : i + MICRO], m[i : i + MICRO], empty, y[i : i + MICRO], np.float32(1)
                )
            losses.append(float(loss))
            batch_grad.append(h)
        h = mean(*batch_grad)
        lr = np.float32(R.lr_at(PLAN, 1, step))
        old = weights
        weights, mom = apply(weights, mom, h, lr)
        step += 1
        if step % 256 == 0 or step == until:
            norm = float(optax.global_norm(h))
            update = float(optax.global_norm(jax.tree.map(jnp.subtract, weights, old)))
            if not np.isfinite([norm, update, *losses]).all() or update <= 0:
                raise FloatingPointError("Invalid update")
            scores = evaluate(retention(step))
            clock = elapsed + time.monotonic() - start
            R.write_json(
                OUT / f"step-{step:05d}.json",
                dict(
                    step=step,
                    loss=float(np.mean(losses)),
                    lr=float(lr),
                    retention=retention(step).tolist(),
                    panels=scores,
                    grad_norm=norm,
                    parameter_update_norm=update,
                    gpu_wall_seconds=clock,
                    device=measured_gpu(),
                ),
            )
            with R.atomic_output(OUT / f"draws-{step:05d}.npz", "wb") as f:
                np.savez_compressed(
                    f, draws=np.concatenate(records).astype("i4"), first_step=step - len(records)
                )
            R.tree_save(state, (weights, mom, np.int32(step), np.float32(clock)))
            if step >= NATIVE_FROM and (step % 1024 == 0 or step == until):
                R.tree_save(OUT / f"weights-{step}.npz", weights)
            print(
                step,
                scores["utterance"]["hits"],
                scores["array"]["hits"],
                scores["held_6ch_clean"]["hits"],
                flush=True,
            )
            losses, records = [], []


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--until", type=int, default=5120)
    args = p.parse_args()
    with ExitStack() as locks:
        for name in ("large-gpu.lock", "dicow-second-gpu.lock"):
            f = locks.enter_context((R.ART / name).open("rb"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args.until)
