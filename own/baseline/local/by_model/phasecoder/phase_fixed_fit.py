"""Fit the frozen 64 physically specified windows; log transfer panels and restartable optimizer state."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".15")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_pipeline_data import BASE, R
from phase_pipeline_subset import make_bank, score
from phase_pipeline_train import guard, measured_gpu
from phase_reference import public
from phase_scratch import functions
import jax
import jax.numpy as jnp
import numpy as np
import optax

RUN = BASE / "audit/phase-learning-20261211"
RAM = Path("/dev/shm/phase-learning-20261211")
BATCH = 64
MICRO = 16


def relative_phase(x, xyz, fraction=1.0):
    """Keep magnitude and express each STFT bin's phase relative to the most central mic."""
    mag, phase = jnp.split(x, 2, axis=-1)
    center = xyz.mean(axis=1, keepdims=True)
    mic = jnp.argmin(jnp.sum((xyz - center) ** 2, axis=-1), axis=1)
    reference = jnp.take_along_axis(phase, mic[:, None, None, None], axis=-1)
    delta = phase - fraction * reference
    return jnp.concatenate((mag, jnp.arctan2(jnp.sin(delta), jnp.cos(delta))), axis=-1)


def resources(backend, start=False):
    if backend == "gpu":
        while True:
            try:
                guard(start=start)
                break
            except SystemExit as exc:
                if not str(exc).startswith("Memory pressure"):
                    raise
                print("GPU paused", exc, flush=True)
                time.sleep(10)
        if sum(p.stat().st_size for p in RUN.rglob("*") if p.is_file()) + 100000000 > 3e9:
            raise SystemExit("Run storage cap")
        if start:
            script = BASE / "local/tools/training_disk_preflight.py"
            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    str(RUN),
                    "--data",
                    "0",
                    "--checkpoints",
                    "200000000",
                    "--temporary",
                    "150000000",
                    "--reserve",
                    "20000000000",
                    "--capture-seconds",
                    "3300",
                ],
                check=True,
            )
        if start and (
            float(os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]) > 0.15 or measured_gpu()[2] < 2800
        ):
            raise SystemExit("Small GPU lease unavailable")
    else:
        if R.mem_available_kb() < 11 * 1024 * 1024 or shutil.disk_usage("/dev/shm").free < 1e9:
            raise SystemExit("Host or RAM disk budget exhausted")
        pressure = {
            a.split()[0]: float(a.split()[1].split("=")[1])
            for a in Path("/proc/pressure/memory").read_text().splitlines()
        }
        while pressure["some"] > 1 or pressure["full"] > 0.1:
            if R.mem_available_kb() < 11 * 1024 * 1024:
                raise SystemExit("Host memory floor")
            print("CPU paused for memory pressure", pressure, flush=True)
            time.sleep(10)
            pressure = {
                a.split()[0]: float(a.split()[1].split("=")[1])
                for a in Path("/proc/pressure/memory").read_text().splitlines()
            }


def run(args):
    resources(args.backend, True)
    assert jax.default_backend() == args.backend
    folder = "fixed-" + args.model + ("-relative-phase" if args.relative_phase else "")
    run = (RAM if args.backend == "cpu" else RUN) / folder
    run.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        leases = [run / "run.lock"]
        if args.backend == "gpu":
            leases = [R.ART / "large-gpu.lock", R.ART / "dicow-second-gpu.lock"] + leases
        for path in leases:
            fp = locks.enter_context(path.open("a" if path.parent == run else "rb"))
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank, manifest = make_bank()
        ref = json.loads((BASE / "audit/phase-pipeline-20261211/subset-manifest.json").read_bytes())
        assert manifest == ref
        context = R.build(R.MEDIUM, seed=712) if args.model == "medium" else public(712)
        hp, _, weights, _, u = context
        kind = {"small": "reference", "medium": "medium", "corrected": "corrected"}[args.model]
        pred, grad, apply, tx = functions(context, kind)
        mom = tx.init(weights)
        begin = time.monotonic()
        step = 0
        elapsed = 0.0
        empty = np.zeros((MICRO, 1), "f4")
        config = dict(
            seed=712,
            batch=BATCH,
            micro=MICRO,
            optimizer=dict(name="adamw", **R.CFG["adamw"]),
            lr=3e-4,
            architecture=kind,
            backend=args.backend,
            schedule="constant diagnostic",
            corpus_sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        )
        config_path = run / "config.json"
        if args.relative_phase:
            config["features"] = "modified: wrapped phase relative to nearest array-centroid mic"
        if config_path.exists():
            assert json.loads(config_path.read_bytes()) == config
        R.write_json(config_path, config)
        state = run / "resume.npz"
        if state.exists():
            weights, mom, n, clock = R.tree_load(state, (weights, mom, np.int32(0), np.float32(0)))
            step = int(n)
            elapsed = float(clock)

        @jax.jit
        def feat(w, c):
            x = u.get_mag_phase_features(w, hparams=hp)
            return relative_phase(x, c) if args.relative_phase else x

        panels = {
            k: (
                np.concatenate(
                    [
                        np.asarray(feat(q, xyz))
                        for q, xyz in zip(np.split(w, 4), np.split(c, 4), strict=True)
                    ]
                ),
                R.mpe_batch(c).astype("f4"),
                y,
                t,
            )
            for k, (w, c, y, t) in bank.items()
        }
        del bank
        plus = jax.jit(lambda a, b: jax.tree.map(jnp.add, a, b))
        scale = jax.jit(lambda a: jax.tree.map(lambda b: b / 4, a))
        distance = jax.jit(lambda a, b: optax.global_norm(jax.tree.map(jnp.subtract, a, b)))

        def record(names, gn=None, un=None, checkpoint=False):
            result = {}
            for name in names:
                x, m, y, t = panels[name]
                pieces = [
                    pred(weights, x[i : i + MICRO], m[i : i + MICRO], empty) for i in range(0, BATCH, MICRO)
                ]
                value = score(list(map(np.concatenate, zip(*pieces))), y, t)
                value["mean_no_source_probability"] = float(
                    jax.nn.softmax(np.concatenate([a for a, _, _ in pieces]), axis=-1)[:, 37].mean()
                )
                result[name] = value
            total = elapsed + time.monotonic() - begin
            if checkpoint:
                R.tree_save(state, (weights, mom, np.int32(step), np.float32(total)))
            receipt = dict(
                step=step,
                examples_seen=step * BATCH,
                grad_norm=gn,
                parameter_update_norm=un,
                compute_seconds=total,
                panels=result,
            )
            path = run / f"step-{step:05d}.json"
            R.write_json(path, receipt)
            print(step, result["train"]["hits"], round(result["train"]["loss"], 4), total, flush=True)
            return result["train"]

        if not step:
            record(panels)
        else:
            prior = json.loads((run / f"step-{step:05d}.json").read_bytes())["panels"]["train"]
            if (
                prior["hits"] == 64
                and prior["elevation_exact"] == 1
                and prior["distance_exact"] == 1
                and (run / "weights.npz").exists()
            ):
                return
        x, m, y, _ = panels["train"]
        while step < args.until:
            resources(args.backend)
            perm = np.random.default_rng([94815, step]).permutation(BATCH)
            gs = None
            for ids in np.split(perm, 4):
                loss, g = grad(weights, x[ids], m[ids], empty, y[ids], np.float32(1))
                gs = g if gs is None else plus(gs, g)
            gs = scale(gs)
            prev = weights
            weights, mom = apply(weights, mom, gs, np.float32(3e-4))
            jax.block_until_ready(weights)
            step += 1
            if step in (1, 8, 16, 32) or step % 32 == 0 or step == args.until:
                gn, un = float(optax.global_norm(gs)), float(distance(weights, prev))
                if not np.isfinite(float(loss) + gn + un) or un <= 0:
                    raise ValueError(f"Invalid update {step}")
                res = record(["train"], gn, un)
                mastered = (
                    res["hits"] == 64
                    and res["elevation_exact"] == 1
                    and res["distance_exact"] == 1
                    and res["no_source"] == 0
                )
                if (
                    step in (1, 8, 32)
                    or step % 128 == 0
                    or mastered
                    or step == args.until
                    or time.monotonic() - begin >= args.minutes * 60
                ):
                    record(panels, gn, un, True)
                    R.tree_save(run / "weights.npz", weights)
                    if mastered or time.monotonic() - begin >= args.minutes * 60:
                        break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["small", "medium", "corrected"])
    parser.add_argument("--backend", choices=["cpu", "gpu"], required=True)
    parser.add_argument(
        "--relative-phase", action="store_true", help="Independent input representation experiment"
    )
    parser.add_argument("--until", type=int, default=2048)
    parser.add_argument("--minutes", type=int, choices=range(1, 56), default=45, metavar="1..55")
    run(parser.parse_args())
