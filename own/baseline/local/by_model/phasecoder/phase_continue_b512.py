"""Continue the frozen B512 Small run on its expanding deterministic RIR population."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.special import entr, softmax
from phase_shuffle_train import (
    MICRO,
    NROOMS,
    PER_BLOCK,
    PLAN,
    PREFILLED,
    REPLAY_BLOCKS,
    REPLAY_START,
    R,
    RUN,
    SEED,
    SNIPPETS,
    WINDOW,
    block_at,
    cached_block,
    digest,
    fill,
    functions,
    independent_rooms,
    measure,
    measured_gpu,
    next_boundary,
    public,
    read_block,
    replay_blocks,
    resources,
)

MILESTONES = (5000, 10000, 25000, 50000, 60000, 75000)


def exact_null_features(x, labels, blank):
    absent = labels[:, 0] == 37
    if not np.any(absent):
        return 0, 0
    changed = np.any(x[absent] != blank, axis=(1, 2, 3))
    x[absent] = blank
    return int(absent.sum()), int(changed.sum())


def run(
    out,
    until,
    cache=None,
    mode="hybrid",
    workers=4,
    crossed_start=None,
    exact_null_from=None,
    canonical_nyquist_from=None,
):
    resources("gpu", start=True)
    if (
        jax.default_backend() != "gpu"
        or float(os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]) > 0.15
    ):
        raise ValueError("GPU lease")
    if not 0 < until <= 670000:
        raise ValueError(until)
    jax.config.update("jax_default_matmul_precision", "highest")
    hp, g, w, r, u = ctx = public(712)
    pred, grad, apply, tx = functions(ctx, "reference")
    render = R.make_fns(g, r, hp, u)["wave"]

    def prepare_feature(wave):
        x = u.get_mag_phase_features(wave, hparams=hp)
        if canonical_nyquist_from is not None:
            from phase_nyquist import canonical

            x = canonical(x)
        return x

    feature = jax.jit(prepare_feature)
    empty = jnp.zeros((MICRO, 1))
    plus = jax.jit(lambda a, b: jax.tree.map(jnp.add, a, b))
    avg = jax.jit(lambda a: jax.tree.map(lambda v: v * (MICRO / 512), a))
    mom = tx.init(w)
    out.mkdir(exist_ok=True, parents=True)
    files = R.libri_files("train-clean-100")
    config = dict(
        seed=712,
        micro=MICRO,
        batch=512,
        plan=PLAN,
        crop_seed=SEED,
        slot_population=SNIPPETS,
        rir_population=2 * NROOMS,
        window=WINDOW,
        updates_per_block=PER_BLOCK,
        files=[f.stem for f in files],
        code=digest(Path(__file__)),
        prefill={str(p.relative_to(RUN)): digest(p) for p, _ in PREFILLED},
    )
    config["acoustic_replay"] = dict(start=REPLAY_START, blocks=REPLAY_BLOCKS)
    if not (out / "resume.npz").is_file() or not (out / "config.json").is_file():
        raise ValueError(
            "Copy the parent resume.npz and config.json into the continuation directory"
        )
    saved = json.loads((out / "config.json").read_text())
    state = out / "resume.npz"
    w, mom, n, prev = R.tree_load(state, (w, mom, np.int32(0), np.float32(0)))
    step = int(n)
    old = dict(config, code=saved.get("code"))
    legacy_codes = {
        "f3c37ac2eb5277e356dc055bcd993179adbccc463f283d3290e7d4576034d716",
        "b4813a20f7fa3c98faf72346a8c2d5ff0c8237f8b0e0faf805c03d67c6da7084",
        config["code"],
    }
    make_features, get_block = fill, read_block
    at, boundary, window = block_at, next_boundary, WINDOW
    if crossed_start is not None:
        import phase_crossed_rooms as crossed

        if step < crossed_start:
            raise ValueError(
                "Crossed population starts at the recorded transition update"
            )
        window = crossed.WINDOW
        at = lambda n: (n - crossed_start) // crossed.UPDATES_PER_BLOCK
        boundary = lambda n: crossed_start + (at(n) + 1) * crossed.UPDATES_PER_BLOCK
        make_features, get_block = crossed.fill, crossed.read_block
        config["crossed_population"] = dict(
            start=crossed_start,
            window=window,
            physical_rooms=NROOMS // 4,
            sources_per_geometry=8,
            updates_per_block=crossed.UPDATES_PER_BLOCK,
            room_code=digest(Path(crossed.__file__)),
            ism_code=digest(Path(__file__).with_name("phase_shoebox.cpp")),
            adapter_code=digest(Path(__file__).with_name("phase_compact_ism.py")),
        )
        if not (out / "crossed-parent.json").exists():
            if (
                step != crossed_start
                or saved != old
                or saved["code"] not in legacy_codes
            ):
                raise ValueError(
                    "Transition requires the exact parent state and config"
                )
            R.write_json(
                out / "crossed-parent.json",
                dict(step=step, state_sha256=digest(state), config=saved),
            )
    if canonical_nyquist_from is not None and (
        exact_null_from is None or step < canonical_nyquist_from
    ):
        raise ValueError(
            "Canonical Nyquist features require the saved exact-support checkpoint"
        )
    if exact_null_from is not None:
        if crossed_start is None or step < exact_null_from:
            raise ValueError(
                "Exact unsupported-window silence requires its crossed parent"
            )
        previous = dict(
            config,
            code="71d63026919f930cd22e8869a510825f7b52d6e14ee3b9fc74347271f86a0750",
        )
        config["exact_null_from"] = exact_null_from
        preceding = dict(
            config,
            code="142f08967af6f3ae1ce230acc64118e57000836a589c90b4de6137c541288975",
        )
        if canonical_nyquist_from is not None:
            old_config = dict(config, code=saved.get("code"))
            config["canonical_nyquist_from"] = canonical_nyquist_from
            config["canonical_nyquist_code"] = digest(
                Path(__file__).with_name("phase_nyquist.py")
            )
            if saved != config:
                if (
                    step != canonical_nyquist_from
                    or saved != old_config
                    or int(mom[0].count) != step
                    or saved["code"]
                    not in (
                        preceding["code"],
                        "680621db2d9d8e00b0b70a1553fc49c44dbd5eb0b18c4a5ad96dc6764a2cc38e",
                    )
                ):
                    raise ValueError(
                        "Expected the recorded native checkpoint for the Nyquist transition"
                    )
                R.write_json(
                    out / "nyquist-parent.json",
                    dict(step=step, state_sha256=digest(state), config=saved),
                )
        elif saved == preceding and saved != config:
            R.write_json(
                out / f"resource-parent-{step}.json",
                dict(step=step, state_sha256=digest(state), config=saved),
            )
        elif saved != config:
            if (
                step != exact_null_from
                or saved != previous
                or int(mom[0].count) != step
            ):
                raise ValueError("Unexpected state for exact-silence transition")
            R.write_json(
                out / "exact-null-parent.json",
                dict(step=step, state_sha256=digest(state), config=saved),
            )
    elif saved != config:
        if saved != old or saved["code"] not in legacy_codes:
            raise ValueError("Resume identity changed")
        R.write_json(out / "config-before-milestones.json", saved)
    R.write_json(out / "config.json", config)
    if step >= until:
        return
    if int(mom[0].count) != step:
        raise ValueError("AdamW count differs from completed sampler updates")
    norms = jax.jit(
        lambda gradient, old, new: (
            optax.global_norm(gradient),
            optax.global_norm(jax.tree.map(jnp.subtract, new, old)),
        )
    )
    held = independent_rooms(render)
    panels = {
        k: (np.asarray(feature(wave)), R.mpe_batch(xyz).astype("f4"), lab, truth)
        for k, (wave, xyz, lab, truth) in held.items()
    }
    zero = {
        c: np.asarray(feature(np.zeros((1, 4000, c), "f4")))[0] for c in range(3, 9)
    }

    def evaluate():
        result = {}
        for k, (x, m, y, t) in panels.items():
            logits = [
                pred(w, x[i : i + MICRO], m[i : i + MICRO], empty)
                for i in range(0, len(y), MICRO)
            ]
            heads = list(map(np.concatenate, zip(*logits)))
            result[k] = measure(heads, y, t)
            active = y[:, 0] != 37
            azimuth = heads[0][active, :37]
            result[k]["direction_entropy_nats"] = float(
                entr(softmax(azimuth, axis=1)).sum(1).mean()
            )
            angles = R.grids()[0][azimuth.argmax(axis=1)]
            result[k]["direction_only_acc10"] = float(
                (np.abs((angles - t[active, 0] + 180) % 360 - 180) <= 10).mean()
            )
        return result

    if step == 0:
        R.write_json(out / "initial.json", evaluate())
    sys.path[:] = [p for p in sys.path if "followup-20261205" not in p]
    then = time.monotonic()
    with ExitStack() as stack:
        pool = stack.enter_context(
            ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("spawn")
            )
        )
        producer = stack.enter_context(ThreadPoolExecutor(3))
        sampler = stack.enter_context(ThreadPoolExecutor(1))

        def materialize(i, loaded):
            arrays, proof = make_features(loaded, files, render, feature)
            if exact_null_from is not None:
                # FFT roundoff beyond the last nonzero tap has an arbitrary
                # phase. Its mathematical waveform and training target are silent.
                blanks = replaced = 0
                for c, (_, x, _, label) in arrays.items():
                    n, changed = exact_null_features(x, label, zero[c])
                    blanks += n
                    replaced += changed
                proof.update(
                    unsupported_windows=blanks, corrected_fft_features=replaced
                )
            path = out / f"block-{i}.json"
            if path.exists():
                assert json.loads(path.read_text())["ingredients"] == [
                    list(v) for v in proof["ingredients"]
                ]
            else:
                R.write_json(path, proof)
            return arrays

        def load(i):
            period = (NROOMS + 31) // 32
            key = i % period
            return cached_block(
                key,
                cache,
                lambda: get_block(key, pool),
                require=mode == "precomputed",
                write_missing=False,
            )

        # Keep three upcoming blocks in flight so a single long-RT60 room does
        # not idle the whole process pool at each 32-room boundary.
        upcoming = {}

        def prefetch(first_needed):
            if mode != "online":
                last = min(first_needed + 3, at(until - 1) + window)
                for i in range(first_needed, last):
                    if i not in upcoming:
                        upcoming[i] = producer.submit(load, i)

        first = at(step)
        prefetch(first + window)
        working = [materialize(i, load(i)) for i in range(first, first + window)]
        replay = {}
        while step < until:
            index = at(step)
            if crossed_start is None and step >= REPLAY_START and not replay:
                replay = {i: materialize(i, load(i)) for i in replay_blocks(index)}
            sampled_replay = list(replay)
            milestone = next((n for n in MILESTONES if n > step), until)
            stop = min(
                until,
                milestone,
                boundary(step),
                REPLAY_START if step < REPLAY_START else until,
            )
            tick = time.monotonic()
            advance = stop < until and at(stop) != index
            future = upcoming.pop(index + window, None) if advance else None
            # The CPU gathers one microbatch ahead, applying the source dropout AFTER propagation.
            index_by_c = {
                c: [
                    (b[c], i)
                    for b in [*working, *replay.values()]
                    if c in b
                    for i in range(len(b[c][0]))
                ]
                for c in range(3, 9)
            }

            def sample(s, i):
                rng = np.random.default_rng([129817, s, i])
                c = int(rng.integers(3, 9))
                entries = index_by_c[c]
                selected = [entries[v] for v in rng.integers(len(entries), size=MICRO)]
                ids, x, m, y = [
                    np.stack([arrays[k][j] for arrays, j in selected]) for k in range(4)
                ]
                silent = rng.random(MICRO) < R.P_SPEECH_DROP
                x[silent] = zero[c]
                y[silent] = (37, 17, 12)
                return x, m, y, np.stack([ids, y[:, 0]], axis=1)

            logs = []
            draws = []
            host = 0.0
            opt_time = 0.0
            compute = 0.0
            profile = dict(microbatches=0, h2d_s=0.0, forward_backward_s=0.0)
            for s in range(step, stop):
                pending = sampler.submit(sample, s, 0)
                gradients = None
                for i in range(512 // MICRO):
                    t = time.monotonic()
                    x, m, y, draw = pending.result()
                    host += time.monotonic() - t
                    if i + 1 < 512 // MICRO:
                        pending = sampler.submit(sample, s, i + 1)
                    t = time.monotonic()
                    profiled = (
                        crossed_start is not None and (s - crossed_start) % 128 == 0
                    )
                    if profiled:
                        pt = time.monotonic()
                        x, m, y = jax.block_until_ready(jax.device_put((x, m, y)))
                        profile["h2d_s"] += time.monotonic() - pt
                        pt = time.monotonic()
                    loss, h = grad(w, x, m, empty, y, np.float32(1))
                    if profiled:
                        jax.block_until_ready((loss, h))
                        profile["microbatches"] += 1
                        profile["forward_backward_s"] += time.monotonic() - pt
                    gradients = h if gradients is None else plus(gradients, h)
                    logs.append(float(loss))
                    draws.append(draw)
                    compute += time.monotonic() - t
                t = time.monotonic()
                lr = R.lr_at(PLAN, 1, s)
                gradient = avg(gradients)
                previous_weights = w
                w, mom = apply(w, mom, gradient, np.float32(lr))
                if s + 1 == stop:
                    gradient_norm, update_norm = map(
                        float, norms(gradient, previous_weights, w)
                    )
                jax.block_until_ready(w)
                opt_time += time.monotonic() - t
            if not np.isfinite(logs).all():
                raise FloatingPointError(stop)
            step = stop
            update_s = time.monotonic() - tick
            t = time.monotonic()
            wait = fill_s = 0.0
            if advance:
                loaded = future.result() if future is not None else load(index + window)
                wait = time.monotonic() - t
                prefetch(index + window + 1)
                t = time.monotonic()
                previous = working.pop(0)
                working.append(materialize(index + window, loaded))
                if replay:
                    keep = replay_blocks(index + 1)
                    replay[index] = previous
                    replay = {i: replay[i] for i in keep}
                fill_s = time.monotonic() - t
            with R.atomic_output(out / f"draws-{step}.npz", "wb") as f:
                np.savez_compressed(
                    f,
                    slot_and_azimuth=np.stack(draws).reshape(-1, 512, 2),
                    micro_loss=np.array(logs),
                )
            save_state = (
                crossed_start is None
                or (step - crossed_start) % 128 == 0
                or step in MILESTONES
                or step == until
            )
            metrics = evaluate() if save_state else {}
            elapsed = float(prev) + time.monotonic() - then
            t = time.monotonic()
            if save_state:
                R.tree_save(state, (w, mom, np.int32(step), np.float32(elapsed)))
                if step in MILESTONES:
                    # resume.npz is atomically replaced at the next save.
                    snapshot = out / f"state-{step}.npz"
                    pending = snapshot.with_suffix(".pending")
                    pending.unlink(missing_ok=True)
                    os.link(state, pending)
                    os.replace(pending, snapshot)
            ck = time.monotonic() - t
            R.write_json(
                out / f"step-{step}.json",
                dict(
                    step=step,
                    loss=float(np.mean(logs)),
                    lr=lr,
                    panels=metrics,
                    gradient_norm=gradient_norm,
                    parameter_update_norm=update_norm,
                    workers=workers,
                    adam_count=int(mom[0].count),
                    pipeline_mode=mode,
                    replayed_blocks=sampled_replay,
                    training_session_s=elapsed,
                    sample_exposure=step * 512,
                    update_s=update_s,
                    host_wait_s=host,
                    synchronized_profile=profile,
                    grad_and_h2d_s=compute,
                    optimizer_s=opt_time,
                    cold_wait_s=wait,
                    cache_fill_s=fill_s,
                    checkpoint_s=ck,
                    gpu_snapshot=measured_gpu(),
                    peak_device_bytes=jax.devices()[0].memory_stats()[
                        "peak_bytes_in_use"
                    ],
                ),
            )
            if (
                step == until
                or (crossed_start is None and step % 512 == 0)
                or step in MILESTONES
            ):
                R.tree_save(out / f"weights-{step}.npz", w)
            if metrics:
                print(
                    step,
                    np.mean(logs),
                    [metrics[f"held_{c}ch_clean"]["hits"] for c in (4, 6, 8)],
                    flush=True,
                )
            try:
                resources("gpu")
            except SystemExit as exc:
                if not save_state and str(exc).startswith(
                    "GUARD phase-pipeline: MemAvailable"
                ):
                    # Release the lease after preserving this already completed optimizer update.
                    R.tree_save(state, (w, mom, np.int32(step), np.float32(elapsed)))
                    R.write_json(
                        out / f"memory-stop-{step}.json",
                        dict(step=step, state_sha256=digest(state), reason=str(exc)),
                    )
                raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument(
        "--mode", choices=("hybrid", "online", "precomputed"), default="hybrid"
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--crossed-start", type=int)
    p.add_argument("--exact-null-from", type=int)
    p.add_argument("--canonical-nyquist-from", type=int)
    a = p.parse_args()
    if a.workers < 1:
        p.error("workers must be positive")
    if a.mode == "precomputed" and a.cache is None:
        p.error("--precomputed mode requires --cache")
    run(
        a.output,
        a.until,
        a.cache,
        a.mode,
        a.workers,
        a.crossed_start,
        a.exact_null_from,
        a.canonical_nyquist_from,
    )
