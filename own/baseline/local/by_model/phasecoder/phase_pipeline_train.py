"""Resume the fixed-subset test or one bounded paper-scale-schedule training segment."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import json
from importlib.metadata import version
import os
import multiprocessing
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

# Configure the established small GPU lease before importing JAX.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".15")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_pipeline_data import OUT, R
from phase_pipeline_subset import make_bank, score
from phase_pipeline_stream import Stream, NROOMS, SNIPPETS, UPDATES_PER_BLOCK
from phase_reference import public
from phase_scratch import functions
import jax
import jax.numpy as jnp
import numpy as np
import optax

ROOT = OUT / "training"
PLAN = dict(R.CFG, stage1_horizon=1500000, stage2_warmup=2000, stage2_steps=30000)
MICRO = 16


def guard(start=False):
    free = shutil.disk_usage("/").free
    if start and free < 25e9:
        raise SystemExit(f"Awaiting 25 GB on root. Available {free / 1e9:.2f} GB.")
    R.guards("phase-pipeline")
    used = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    if used + 100_000_000 > 3_000_000_000:
        raise SystemExit("Training stream reached its 3 GB envelope")
    pressure = Path("/proc/pressure/memory").read_text().splitlines()
    values = {line.split()[0]: float(line.split()[1].split("=")[1]) for line in pressure}
    if values["some"] > 1 or values["full"] > 0.1:
        raise SystemExit(f"Memory pressure {values}")
    if shutil.disk_usage(OUT).free < 20e9 or R.mem_available_kb() < 11 * 1024 * 1024:
        raise SystemExit("Storage or host memory floor reached")


def guarded_wait(start=False):
    while True:
        try:
            guard(start=start)
            return
        except SystemExit as exc:
            if not str(exc).startswith("Memory pressure"):
                raise
            print("Paused for transient memory pressure", exc, flush=True)
            time.sleep(10)


def independent_rooms(render):
    win = R.Window()
    win.keys = [0]
    win.shards = {0: R.load_shard(R.VALBANK)}
    win.counts = [len(win.shards[0]["room"])]
    pool = R.load_pool(R.val_pool_files(160))
    noise = R.load_esc({5})
    panels = {}
    for c in (4, 6, 8):
        for noisy in (False, True):
            b = R.assemble(
                np.random.default_rng([491430, c, int(noisy)]),
                c,
                64,
                win,
                pool,
                noise if noisy else None,
                label_rir_support=True,
            )
            keys = ("spc", "rir", "keep_s", "dsp", "drir", "keep_d", "snr")
            waves = np.concatenate(
                [
                    np.asarray(render({k: b[k][i : i + 16] for k in keys if k in b}))
                    for i in range(0, 64, 16)
                ]
            )
            panels[f"held_{c}ch_" + ("noisy" if noisy else "clean")] = (
                waves,
                b["mics"],
                b["lab"],
                b["truth"],
            )
    return panels


def measured_gpu():
    fields = "utilization.gpu,memory.used,memory.free"
    line = subprocess.check_output(
        ["nvidia-smi", "-i", "0", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], text=True
    )
    return list(map(int, line.strip().split(",")))


def microbatches(stream, step, count, size, producer=None):
    """At most one pending host batch. The stream is accessed serially in draw order."""
    if producer is None:
        for index in range(count):
            yield stream.batch(step, index, size)
        return
    pending = producer.submit(stream.batch, step, 0, size)
    for index in range(count):
        batch = pending.result()
        if index + 1 < count:
            pending = producer.submit(stream.batch, step, index + 1, size)
        yield batch


def run(args):
    guarded_wait(start=True)
    fixed = args.stage.startswith("fixed")
    medium = args.stage == "fixed-medium"
    noisy = args.stage == "noisy"
    batch = 64 if fixed else 512
    cap = 2048 if fixed else 30000 if noisy else 670000
    if not 0 < args.until <= cap:
        raise SystemExit(f"--until must be in 1..{cap}")
    directory = ROOT / args.stage
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for path in [R.ART / "large-gpu.lock", R.ART / "dicow-second-gpu.lock", directory / ".lock"]:
            if path.parent != directory and not path.exists():
                raise RuntimeError(f"Missing lease {path}")
            lock = stack.enter_context(path.open("a" if path.parent == directory else "rb"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Include reserved working space from the existing disk preflight.
        script = Path(__file__).resolve().parents[2] / "tools/training_disk_preflight.py"
        subprocess.run(
            [
                sys.executable,
                str(script),
                str(directory),
                "--data",
                str(400_000_000 if not fixed else 0),
                "--checkpoints",
                "200000000",
                "--temporary",
                "150000000",
                "--reserve",
                "20000000000",
                "--capture-seconds",
                str(args.minutes * 60),
            ],
            check=True,
        )
        if measured_gpu()[2] < 2800 or float(os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]) > 0.15:
            raise SystemExit("Small GPU lease unavailable")
        if jax.default_backend() != "gpu":
            raise SystemExit("GPU lease required")
        start = time.perf_counter()
        bank, manifest = make_bank()
        identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        ctx = R.build(R.MEDIUM, seed=712) if medium else public(712)
        hp, g, weights, rest, u = ctx
        fn, grad, apply, tx = functions(ctx, "medium" if medium else "reference")
        mom = tx.init(weights)
        state = directory / "resume.npz"
        log = directory / "config.json"
        recipe_sources = [
            "phase_pipeline_train.py",
            "phase_pipeline_stream.py",
            "phase_pipeline_subset.py",
            "phase_pipeline_data.py",
            "phase_scratch.py",
        ]
        paths = [Path(__file__).with_name(n) for n in recipe_sources] + [Path(R.__file__)]
        config = dict(
            stage=args.stage,
            micro=MICRO,
            batch=batch,
            manifest_sha256=identity,
            seed=712,
            code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        )
        config["dependencies"] = {
            k: version(k)
            for k in [
                "flax",
                "optax",
                "jax",
                "jaxlib",
                "numpy",
                "scipy",
                "soundfile",
                "pyroomacoustics",
            ]
        }
        if not fixed:
            digest = hashlib.sha256()
            for path in R.libri_files("train-clean-100"):
                digest.update(str(path.relative_to(R.LIBRI)).encode() + b"\0")
                with path.open("rb") as audio:
                    digest.update(hashlib.file_digest(audio, "sha256").digest())
            config["speech_corpus_sha256"] = digest.hexdigest()
        if noisy:
            with R.ESC_NPZ.open("rb") as noise:
                config["noise_sha256"] = hashlib.file_digest(noise, "sha256").hexdigest()
            parent = ROOT / "clean" / f"weights-{args.parent_step}.npz"
            config["parent"] = str(parent)
            config["parent_sha256"] = hashlib.sha256(parent.read_bytes()).hexdigest()
            weights = R.tree_load(
                parent, weights
            )  # stage-local Adam reset is a documented local assumption
        migration = False
        if log.exists():
            saved = json.loads(log.read_text())
            # The predecessor uses exactly this sequential batch generator. Preserve its
            # receipt and permit this single code migration when every other field matches.
            previous = dict(config, code_sha256=dict(config["code_sha256"]))
            previous["code_sha256"]["phase_pipeline_train.py"] = (
                "a2c6a42ab7403903fb2987e47630e9ff2d5dd527f433522c721123a2e29a8efb"
            )
            migration = saved != config and saved == previous
            if saved != config and not migration:
                raise SystemExit("Saved run/config identity differs")
        else:
            R.write_json(log, config)
        # Bitsets record exactly which source RIRs and defined scene slots were consumed.
        rbits = np.zeros((2 * NROOMS + 7) // 8, "u1")
        sbits = np.zeros((SNIPPETS + 7) // 8, "u1")
        step = 0
        total_secs = 0.0
        if state.exists():
            weights, mom, n, rb, sb, elapsed = R.tree_load(
                state, (weights, mom, np.int32(0), rbits, sbits, np.float32(0))
            )
            step = int(n)
            rbits = np.array(rb)
            sbits = np.array(sb)
            total_secs = float(elapsed)
        if step >= args.until:
            if step == args.until and not (directory / f"weights-{step}.npz").exists():
                R.tree_save(directory / f"weights-{step}.npz", weights)
            return
        if migration:
            backup = directory / "config-before-microbatch-prefetch.json"
            if backup.exists() and json.loads(backup.read_text()) != saved:
                raise ValueError("Conflicting predecessor provenance")
            R.write_json(backup, saved)
            R.write_json(log, config)
        streams = []
        if not fixed:
            workers = stack.enter_context(
                ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"))
            )
            for slot in range(2):
                cache = directory / f"rir-slot-{slot}"
                cache.mkdir(exist_ok=True)
                streams.append(Stream(cache, noisy, simulator=workers))
                stack.callback(streams[-1].close)
            producer = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        batch_producer = (
            stack.enter_context(ThreadPoolExecutor(1))
            if args.prefetch_microbatch and not fixed
            else None
        )
        stream = None
        pending = None
        current_block = None
        render = R.make_fns(g, rest, hp, u)["wave"]
        features = jax.jit(lambda w: u.get_mag_phase_features(w, hparams=hp))
        if not fixed:
            bank.update(independent_rooms(render))
        # The public objective ignores the profile argument in both ordinary architectures.
        empty = jnp.zeros((MICRO, 1))
        factor = np.float32(1)
        mean_grads = jax.jit(lambda h: jax.tree.map(lambda v: v * (MICRO / batch), h))
        add = jax.jit(lambda a, b: jax.tree.map(jnp.add, a, b))
        panels = {}
        for name, (w, xyz, y, t) in bank.items():
            m = R.mpe_batch(xyz).astype("f4")
            panels[name] = (
                np.concatenate([np.asarray(features(q)) for q in np.split(w, 4)]),
                m,
                y,
                t,
            )

        def evaluate():
            rows = {}
            for name, (x, m, y, t) in panels.items():
                outs = [
                    fn(weights, x[i : i + MICRO], m[i : i + MICRO], empty)
                    for i in range(0, len(y), MICRO)
                ]
                logits = list(map(np.concatenate, zip(*outs)))
                active = y[:, 0] != 37
                rows[name] = score([z[active] for z in logits], y[active], t[active])
                rows[name]["active"] = int(active.sum())
                rows[name]["negatives"] = int((~active).sum())
                rows[name]["false_active"] = int(np.sum((logits[0].argmax(1) != 37) & ~active))
            return rows

        if step == 0 and not (directory / "initial.json").exists():
            R.write_json(directory / "initial.json", evaluate())
        losses = []
        update_times = []
        loader = 0.0
        session_start = time.perf_counter()
        while step < args.until:
            if time.perf_counter() - start >= args.minutes * 60 and not update_times:
                break
            guarded_wait()
            tick = time.perf_counter()
            if streams:
                data_step = step + (args.parent_step if noisy else 0)
                block = data_step // UPDATES_PER_BLOCK
                if block != current_block:
                    stream = streams[block % 2]
                    if pending is None:
                        stream.prepare(data_step)
                    else:
                        pending.result()
                    current_block = block
                    next_step = (block + 1) * UPDATES_PER_BLOCK
                    pending = (
                        producer.submit(streams[(block + 1) % 2].prepare, next_step)
                        if next_step < args.until + (args.parent_step if noisy else 0)
                        else None
                    )
            load_done = time.perf_counter()
            loader += load_done - tick
            summed = None
            permutation = np.random.default_rng([94815, step]).permutation(64) if fixed else None
            batches = (
                None
                if fixed
                else microbatches(stream, step, batch // MICRO, MICRO, batch_producer)
            )
            for micro in range(batch // MICRO):
                if fixed:
                    x, m, y, _ = panels["train"]
                    ids = permutation[micro * MICRO : (micro + 1) * MICRO]
                    xx, mm, yy = x[ids], m[ids], y[ids]
                else:
                    load_start = time.perf_counter()
                    b = next(batches)
                    render_keys = ("spc", "rir", "keep_s", "dsp", "drir", "keep_d", "snr")
                    xx = features(render({k: b[k] for k in render_keys if k in b}))
                    mm, yy = b["mpe"], b["lab"]
                    loader += time.perf_counter() - load_start
                loss, h = grad(weights, xx, mm, empty, yy, factor)
                losses.append(float(loss))
                if not np.isfinite(losses[-1]):
                    raise FloatingPointError(f"Loss at {step}/{micro}")
                summed = h if summed is None else add(summed, h)
            lr = 3e-4 if fixed else R.lr_at(PLAN, 2 if noisy else 1, step)
            gradients = mean_grads(summed)
            norm = float(optax.global_norm(gradients))
            if not np.isfinite(norm):
                raise FloatingPointError(f"Gradient at {step}")
            weights, mom = apply(weights, mom, gradients, np.float32(lr))
            jax.block_until_ready(weights)
            step += 1
            update_times.append(time.perf_counter() - tick)
            if (
                step in (1, 8)
                or step % 32 == 0
                or step == args.until
                or time.perf_counter() - start >= args.minutes * 60
            ):
                for sampled in streams:
                    for bits, ids in [(rbits, sampled.active_ids), (sbits, sampled.slots)]:
                        pos = np.fromiter(ids, "i8")
                        np.bitwise_or.at(bits, pos // 8, (1 << (pos % 8)).astype("u1"))
                        ids.clear()
                clock = total_secs + time.perf_counter() - session_start
                tic = time.perf_counter()
                R.tree_save(state, (weights, mom, np.int32(step), rbits, sbits, np.float32(clock)))
                checkpoint_seconds = time.perf_counter() - tic
                metrics = evaluate()
                recorded = dict(
                    step=step,
                    sample_exposure=batch * step,
                    prefetch_microbatch=batch_producer is not None,
                    training_code_sha256=config["code_sha256"],
                    loss=float(np.mean(losses)),
                    lr=lr,
                    grad_norm=norm,
                    batch=batch,
                    mean_update_seconds=float(np.mean(update_times)),
                    segment_update_seconds=update_times,
                    sample_per_second=batch * len(update_times) / sum(update_times),
                    loader_including_rir_seconds=loader,
                    session_rir_seconds=sum(s.rir_seconds for s in streams),
                    unique_arrays=int(
                        np.unpackbits(rbits, bitorder="little").reshape(-1, 2).any(1).sum()
                    )
                    if stream
                    else 1,
                    mean_rir_reuse=batch * step / max(1, int(np.unpackbits(rbits).sum()))
                    if stream
                    else None,
                    sampler_block=current_block,
                    transfer_eval_source="independent validation bank and dev-clean",
                    checkpoint_seconds=checkpoint_seconds,
                    checkpoint_bytes=state.stat().st_size,
                    run_gpu_wall_seconds=clock,
                    peak_host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    gpu_snapshot=measured_gpu(),
                    peak_device_bytes=jax.devices()[0].memory_stats().get("peak_bytes_in_use"),
                    source_rirs=int(np.unpackbits(rbits).sum()) if stream else 32,
                    scene_slots=int(np.unpackbits(sbits).sum()) if stream else 64,
                    panels=metrics,
                )
                R.write_json(directory / f"update-{step}.json", recorded)
                print(step, metrics["train"], metrics["development"], flush=True)
                if step == args.until or (not fixed and step % 512 == 0):
                    R.tree_save(directory / f"weights-{step}.npz", weights)
                if time.perf_counter() - start >= args.minutes * 60:
                    break
                losses = []
                update_times = []
                loader = 0.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fixed-small", "fixed-medium", "clean", "noisy"])
    parser.add_argument("--until", type=int, required=True)
    parser.add_argument("--minutes", type=int, default=45, choices=range(1, 56), metavar="1..55")
    parser.add_argument("--parent-step", type=int, default=670000)
    parser.add_argument(
        "--prefetch-microbatch",
        action="store_true",
        help="Prepare one host microbatch while the GPU computes the preceding gradient",
    )
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        guard(start=True)
    else:
        run(args)
