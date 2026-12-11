"""Check sample identity, acoustic support, paired distributions and optimizer algebra."""

import hashlib
import json
import resource
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_pipeline_data import FS, R, OUT, save, circular, pct, convolution
from phase_pipeline_stream import Stream, room, rt60


def attempt_counts(room):
    if "generation_attempts" in room:
        return {"attempts": room["generation_attempts"]}
    return {"attempts": None, "fallback_attempts": room["fallback_attempts"]}


def distributions():
    synth = json.loads((OUT / "physical.json").read_bytes())
    real = json.loads((OUT / "real-features.json").read_bytes())
    result = {}
    for prefix, items in [("local", synth), ("real", real)]:
        groups = {}
        for x in items:
            key = x["room_split"] + "_" + x["kind"] if prefix == "local" else x["split"]
            groups.setdefault(key, []).append(x)
        for key, rows in groups.items():
            active = [
                x for x in rows if (x["speech_active"] if prefix == "local" else len(x["targets"]))
            ]

            def med(k):
                return np.median([x[k] for x in active], axis=0).tolist()

            def hist(k):
                n = np.sum([x[k] for x in active], axis=0)
                return (n / max(1, n.sum())).tolist()

            entry = dict(
                windows=len(rows),
                active=len(active),
                active_ratio=len(active) / len(rows),
                rms=pct([x["rms"] for x in active]),
                peak=pct([x["peak"] for x in active]),
                median_window_magnitude_percentiles=med("magnitude"),
                clipping_fraction=sum(x["over_fullscale"] for x in active)
                / sum(x["samples"] for x in active),
                median_coherence=med("coherence"),
                phase_hist=hist("phase_hist"),
                ipd_hist=hist("ipd_hist"),
                median_spacing_percentiles=med("spacing"),
                median_ipd_cos=med("ipd_cos"),
                distance_m=pct([x["distance"] for x in active if x.get("distance") is not None]),
            )
            if prefix == "local":
                errs = [
                    circular([x[k] for x in active], [x["az"] for x in active])
                    for k in ["physics_az", "public_az"]
                ]
                native = np.array([x["public_native"] != 37 for x in active])
                entry.update(
                    physics_hits=int((errs[0] <= 10).sum()),
                    release_hits=int((errs[1] <= 10).sum()),
                    release_native_emitted=int(native.sum()),
                    release_native_hits=int(((errs[1] <= 10) & native).sum()),
                    delay_error_samples=pct(
                        np.abs(
                            np.concatenate(
                                [np.array(x["wave_tdoa"]) - x["physical_tdoa"] for x in active]
                            )
                        )
                    ),
                    azimuth_deg=pct([x["az"] for x in active]),
                    elevation_deg=pct([x["el"] for x in active]),
                    rt60_target=pct([x["rt60_target"] for x in active]),
                )
            else:
                entry["recordings"] = len({x["recording"] for x in rows})
            result[prefix + "_" + key] = entry
    primary = [x for x in synth if x["kind"] == "mixture"]
    checks = []
    sample_hashes = {}
    for path in sorted((OUT / "physical").glob("batch-*.npz")):
        sample_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        batch = int(path.stem.split("-")[-1])
        with np.load(path) as raw:
            for row in [x for x in primary if x["batch"] == batch]:
                j = row["row"]
                h = raw[f"{j}_rir"]
                dry = raw[f"{j}_speech"]
                w = raw[f"{j}_mixture"]
                support = R.target_reaches_frame(dry, h)
                target = convolution(dry, h)
                observable = bool(np.any(target))
                checks.append(
                    dict(
                        batch=batch,
                        row=j,
                        rir_t20=rt60(h),
                        active_target=bool(row["keep_s"]),
                        exact_support=support,
                        has_target_wave=observable,
                        quiet_source_rms=float(np.sqrt(np.mean(target**2))),
                        cases=[
                            "speech" if row["keep_s"] else "no_speech",
                            "distractor" if row["keep_d"] else "no_distractor",
                        ],
                        reconstructed_relative_l2=row["recon_relative_l2"],
                        max_absolute_error=row["recon_max_error"],
                        rir_main_tap_error_samples=float(
                            np.max(abs(np.array(row["local_rir_peak"]) - row["arrival_samples"]))
                        ),
                    )
                )
                assert not row["keep_s"] or support and observable
                assert w.shape == (4000, row["channels"])
    assert len(checks) == 160
    save("distributions.json", result)
    save("wave-checks.json", dict(rows=checks, sha256=sample_hashes))


def stream_check():
    # Small CPU-only, in-memory physical sample; no training or large on-disk ring.
    import jax
    import optax
    import jax.numpy as jnp
    from phase_pipeline_train import PLAN
    from scipy.special import softmax

    if R.mem_available_kb() < 14 * 1024 * 1024:
        raise SystemExit("Insufficient memory for the CPU sample")
    with tempfile.TemporaryDirectory() as tmp:
        stream = Stream(Path(tmp))
        try:
            times = []
            rts = []
            sizes = []
            hashes = []
            for i in range(6):
                start = time.perf_counter()
                _, rec = room(i)
                times.append(time.perf_counter() - start)
                path = Path(tmp) / f"example-{i}.npz"
                R.write_shard(path, [(i, rec)])
                win = R.Window()
                win.keys = [0]
                win.counts = [2]
                win.shards = {0: R.load_shard(path)}
                stream.bank[3 + i] = win
                sizes.append(path.stat().st_size)
                rts.append(
                    dict(
                        room=i,
                        target=rec["rt60"],
                        t20=rec["measured_rt60"],
                        decay_scale=rec["decay_scale"],
                        **attempt_counts(rec),
                    )
                )
                hashes.append(hashlib.sha256(rec["rirs"][0].tobytes()).hexdigest())
            assert hashlib.sha256(room(0)[1]["rirs"][0].tobytes()).hexdigest() == hashes[0]
            same = {}
            examples = 0
            for step in range(32):
                b = stream.batch(step, 0, 16)
                for j in range(16):
                    dry = hashlib.sha256(b["spc"][j].tobytes()).hexdigest()
                    ident = (int(b["room_id"][j]), int(b["entry_index"][j]), dry)
                    digest = hashlib.sha256(b["rir"][j].tobytes() + b["mpe"][j].tobytes()).hexdigest()
                    assert same.setdefault(ident, digest) == digest
                examples += 16
            a, b = stream.batch(9, 0, 16), stream.batch(9, 0, 16)
            for k in a:
                np.testing.assert_equal(a[k], b[k])
            assert all(
                x >= 0.1
                for rec in stream.bank.values()
                for j, s in enumerate(rec.shards[0]["src"])
                for x in [
                    np.linalg.norm(
                        s - rec.shards[0]["mics"][j, : 3 + int(rec.shards[0]["room"][j]) % 6].mean(0)
                    )
                ]
            )
        finally:
            stream.close()
    rng = np.random.default_rng(66712)
    # Analytical linear cross-entropy gradients; compares microbatch averaging with whole-batch normalization
    # and a single optax state transition on identical samples. No PhaseCoder model is trained here.
    X = rng.normal(size=(512, 5))
    Y = np.eye(3)[rng.integers(3, size=512)]
    W = rng.normal(size=(5, 3))

    def gradient(x, y):
        return x.T @ (softmax(x @ W, axis=1) - y) / len(x)

    combined = np.mean([gradient(x, y) for x, y in zip(np.split(X, 32), np.split(Y, 32))], axis=0)
    whole = gradient(X, Y)
    tx = optax.adamw(1, **R.CFG["adamw"])
    w = jnp.array(W)
    moment = tx.init(w)

    def one(g):
        return tx.update(jnp.array(g), moment, w)

    leaves, other = map(jax.tree.leaves, [one(combined), one(whole)])
    opt_error = max(float(np.max(abs(np.array(a) - np.array(b)))) for a, b in zip(leaves, other))
    assert np.max(abs(combined - whole)) < 1e-12 and opt_error < 1e-7
    notes = {
        n: dict(
            old=min(1, (n + 1) / 2000) * (1e-5 + 4.5e-5 * (1 + np.cos(np.pi * n / 12288)))
            if n <= 12288
            else None,
            candidate=R.lr_at(PLAN, 1, n),
        )
        for n in [0, 1999, 2000, 12287, 670000, 1500000]
    }
    save(
        "stream-check.json",
        dict(
            examples=examples,
            rooms=6,
            realized_unique_scene_inputs=len(same),
            unique_slots=len(stream.slots),
            repeated_seed_exact=True,
            deterministic_rir_hashes=hashes,
            room_seconds=times,
            bytes_per_two_sources=sizes,
            t20=rts,
            host_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gradient_max_abs=float(np.max(abs(combined - whole))),
            optimizer_update_and_moment_max_abs=opt_error,
            lr=notes,
        ),
    )


def timed_room(i):
    import resource

    _, rec = room(i)
    return dict(
        id=i,
        t20=rec["measured_rt60"],
        **attempt_counts(rec),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        rir_bytes=sum(h.nbytes for h in rec["rirs"]),
    )


def producer_benchmark():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    if R.mem_available_kb() < 14 * 1024 * 1024:
        raise SystemExit("Insufficient host memory")
    prior = json.loads((OUT / "held-materials.json").read_bytes())
    t = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as workers:
        result = list(workers.map(timed_room, [x["id"] for x in prior]))
    elapsed = time.perf_counter() - t
    for a, b in zip(result, prior, strict=True):
        np.testing.assert_equal(a["t20"], b["after"])
    save(
        "producer-timing.json",
        dict(
            workers=2,
            wall_seconds=elapsed,
            rooms_per_second=len(result) / elapsed,
            includes_process_startup=True,
            includes_training=False,
            rows=result,
        ),
    )


def cache_check():
    # Exercise the production cache with one room of each channel count in temporary storage.
    from unittest.mock import patch
    import phase_pipeline_stream as generator

    with tempfile.TemporaryDirectory() as path, patch.object(generator, "BLOCK_ROOMS", 6):
        root = Path(path)
        stream = Stream(root)
        try:
            stream.prepare(0)
            b = stream.batch(1, 0, 16)
            digest = json.loads((root / "rir-cache.json").read_bytes())
            first = [x.stat().st_mtime_ns for x in sorted(root.glob("*.npz"))]
        finally:
            stream.close()
        fresh = Stream(root)
        try:
            fresh.prepare(0)
            assert fresh.simulator is None
            other = fresh.batch(1, 0, 16)
            for k in b:
                np.testing.assert_equal(b[k], other[k])
            assert first == [x.stat().st_mtime_ns for x in sorted(root.glob("*.npz"))]
        finally:
            fresh.close()
        save(
            "cache-check.json",
            dict(
                test_rooms=6,
                stage="data only",
                reopened_without_generation=True,
                repeated_sample_exact=True,
                files=digest["files"],
                total_bytes=sum(x.stat().st_size for x in root.glob("*.npz")),
            ),
        )


if __name__ == "__main__":
    if "--cache" in sys.argv:
        cache_check()
    elif "--producer" in sys.argv:
        producer_benchmark()
    elif "--held-materials" in sys.argv:
        import functools
        from phase_pipeline_stream import material_draw, SEED

        rows = []
        for i in range(600, 612):
            c = 3 + i % 6
            scalar = R.make_room([SEED, i])
            old = R.make_room(
                [SEED, i], materials_for_room=functools.partial(material_draw, i), used_channels=c
            )
            t = time.perf_counter()
            new = room(i)[1]

            def t30(h):
                energy = np.square(h[:c].astype("f8")).sum(0)[::-1].cumsum()[::-1]
                db = 10 * np.log10(np.maximum(energy / energy[0], 1e-20))
                ts = np.flatnonzero((db >= -35) & (db <= -5))
                return float(-60 / np.polyfit(ts / FS, db[ts], 1)[0]) if len(ts) >= 8 else None

            rows.append(
                dict(
                    id=i,
                    target=old["rt60"],
                    scalar=[rt60(h[:c]) for h in scalar["rirs"]],
                    scalar_t30=[t30(h) for h in scalar["rirs"]],
                    before=[rt60(h[:c]) for h in old["rirs"]],
                    after=new["measured_rt60"],
                    before_t30=[t30(h) for h in old["rirs"]],
                    after_t30=[t30(h) for h in new["rirs"]],
                    seconds=time.perf_counter() - t,
                    scale=new["decay_scale"],
                    **attempt_counts(new),
                    geometry=new["geometry_draw"],
                )
            )
        save("held-materials.json", rows)
    else:
        distributions()
        stream_check()
