"""Noisy fine-tuning of the exported native Small with measured, paired room responses."""

import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_fixed_fit import R, RUN, resources
from phase_factorial import measure
from phase_room_continue import OUT as CLEAN, END, GROUPS, SegmentSpeech, digest
from phase_pipeline_train import PLAN, measured_gpu, independent_rooms
from phase_pipeline_subset import make_bank
from phase_reference import public
from phase_scratch import functions
import jax
import jax.numpy as jnp
import numpy as np
import optax

OUT = RUN / "native-noisy"


def run(until, paired_clean=False):
    resources("gpu", start=True)
    assert jax.default_backend() == "gpu"
    jax.config.update("jax_default_matmul_precision", "highest")
    hp, g, w, r, u = ctx = public()
    pred, grad, apply, tx = functions(ctx, "reference")
    clean = RUN / "paired-rotation" if paired_clean else CLEAN
    parent_step = 21504 if paired_clean else END
    folder = RUN / "paired-noisy" if paired_clean else OUT
    parent = clean / f"weights-{parent_step}.npz"
    w = R.tree_load(parent, w)
    mom = tx.init(w)
    folder.mkdir(exist_ok=True)
    config = dict(
        clean_sha256=digest(parent),
        parent_step=parent_step,
        stage_local_adam_reset=True,
        source_sha256=digest(Path(__file__)),
        batch=16,
        micro=8,
        lr=PLAN,
        esc_train_folds=[1, 2, 3, 4],
        esc_sha256=digest(R.ESC_NPZ),
        data="calibrated paired RIR pooled across all eight groups",
    )
    if paired_clean:
        config["data"] = "512 calibrated rooms from both native clean segments, paired speech and distractor paths"
    cp = folder / "config.json"
    saved = json.loads(cp.read_text()) if cp.exists() else None
    if saved and saved != config and not paired_clean and {**saved, "source_sha256": config["source_sha256"]} == config:
        if (folder / f"weights-{until}.npz").exists():
            return
    if saved and saved != config:
        raise ValueError("Mismatched run")
    R.write_json(cp, config)
    step = 0
    elapsed = 0.0
    state = folder / "resume.npz"
    if state.exists():
        w, mom, n, t = R.tree_load(state, (w, mom, np.int32(0), np.float32(0)))
        step, elapsed = int(n), float(t)
    noise = R.load_esc({1, 2, 3, 4})
    win = R.Window()
    shards = [root / f"rooms-{k}.npz" for root in ([CLEAN, clean] if paired_clean else [CLEAN]) for k in range(GROUPS)]
    win.keys = list(range(len(shards)))
    win.shards = {}
    for k, path in enumerate(shards):
        assert digest(path) == json.loads(path.with_suffix(".json").read_text())["sha256"]
        win.shards[k] = R.load_shard(path)
    win.counts = [len(win.shards[k]["room"]) for k in win.keys]
    rooms = np.concatenate([win.shards[k]["room"] for k in win.keys])
    candidates = {c: np.flatnonzero(3 + rooms % 6 == c) for c in range(3, 9)}
    files = R.libri_files("train-clean-100")
    roster = json.loads((clean / "config.json").read_text())["training_files" if paired_clean else "files"]
    by_name = {p.stem: p for p in files}
    files = [by_name[name] for name in roster]
    render = R.make_fns(g, r, hp, u)["wave"]
    feat = jax.jit(lambda v: u.get_mag_phase_features(v, hparams=hp))
    mean = jax.jit(lambda a, b: jax.tree.map(lambda x, y: (x + y) * 0.5, a, b))
    empty = jnp.zeros((8, 1))
    bank, _ = make_bank()
    bank.update(independent_rooms(render))
    panels = {
        k: (
            np.concatenate([np.asarray(feat(q)) for q in np.split(waves, 8)]),
            R.mpe_batch(c).astype("f4"),
            y,
            t,
        )
        for k, (waves, c, y, t) in bank.items()
    }
    del bank

    def evaluate():
        results = {}
        for k, (x, m, y, t) in panels.items():
            outputs = [pred(w, xx, mm, empty) for xx, mm in zip(np.split(x, 8), np.split(m, 8))]
            logits = list(map(np.concatenate, zip(*outputs)))
            results[k] = measure(logits, y, t)
            results[k]["mean_no_source_probability"] = float(jax.nn.softmax(logits[0])[:, 37].mean())
        return results

    if not step:
        R.write_json(folder / "initial.json", evaluate())
    last = None
    losses = []
    records = []
    begin = time.monotonic()
    while step < until:
        if step % 8 == 0:
            resources("gpu")
        group = (step // 256) % 16
        if group != last:
            speech = SegmentSpeech(files[256 * group : 256 * (group + 1)])
            ids = np.array([roster.index(name) for name in speech.names])
            last = group
        rng = np.random.default_rng([15807, step])
        c = int(rng.integers(3, 9))
        dry, crops = speech.draw(rng, R.LH - 1)
        entries = rng.choice(candidates[c], 16)
        b = R.assemble(
            rng,
            c,
            16,
            win,
            list(dry),
            noise,
            aligned_contexts=True,
            fixed_layout=True,
            label_rir_support=True,
            entry_ids=entries,
            room_metadata=True,
            provenance=True,
        )
        x = feat(render({k: b[k] for k in ("spc", "rir", "keep_s", "dsp", "drir", "keep_d", "snr")}))
        hs = []
        for i in (0, 8):
            loss, h = grad(w, x[i : i + 8], b["mpe"][i : i + 8], empty, b["lab"][i : i + 8], np.float32(1))
            hs.append(h)
            losses.append(float(loss))
        h = mean(*hs)
        lr = np.float32(R.lr_at(PLAN, 2, step))
        old = w
        w, mom = apply(w, mom, h, lr)
        records.append(
            np.column_stack(
                (
                    ids[crops[:, 0]],
                    crops[:, 1],
                    2 * b["room_id"] + b["entry_index"] % 2,
                    np.full(16, c),
                    b["lab"][:, 0],
                    b["keep_d"],
                    b["snr"],
                )
            )
        )
        step += 1
        if step % 256 == 0 or step == until:
            delta = float(optax.global_norm(jax.tree.map(jnp.subtract, w, old)))
            norm = float(optax.global_norm(h))
            if not np.isfinite([*losses, delta, norm]).all() or delta <= 0:
                raise FloatingPointError("Invalid update")
            val = evaluate()
            clock = elapsed + time.monotonic() - begin
            with R.atomic_output(folder / f"draws-{step:05d}.npz", "wb") as f:
                np.savez_compressed(f, draws=np.concatenate(records), first_step=step - len(records))
            R.write_json(
                folder / f"step-{step:05d}.json",
                dict(
                    step=step,
                    lr=float(lr),
                    loss=float(np.mean(losses)),
                    grad_norm=norm,
                    parameter_update_norm=delta,
                    panels=val,
                    gpu_wall_seconds=clock,
                    device=measured_gpu(),
                ),
            )
            R.tree_save(state, (w, mom, np.int32(step), np.float32(clock)))
            if step == until:
                R.tree_save(folder / f"weights-{step}.npz", w)
            print(step, [val[f"held_{c}ch_noisy"]["hits"] for c in (4, 6, 8)], flush=True)
            records = []
            losses = []


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--until", type=int, default=3072)
    p.add_argument("--paired-clean", action="store_true", help="Start from the paired-rotation clean endpoint and both calibrated room banks")
    args = p.parse_args()
    with ExitStack() as locks:
        for name in ("large-gpu.lock", "dicow-second-gpu.lock"):
            f = locks.enter_context((R.ART / name).open("rb"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.until, paired_clean=args.paired_clean)
