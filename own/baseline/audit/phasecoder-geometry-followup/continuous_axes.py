"""Frozen gate3d evaluation. Use continuous_axes.sh for the bounded CPU environment."""

import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.fft import irfft, rfft
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "phasecoder-continuous-rotation"
sys.path.insert(0, str(HERE.parents[1] / "recipes"))
import phasecoder_1p5m_gates_20261202 as gate

R = gate.R
N, B = 128, 8
BEARINGS = np.arange(-180.0, 180.0)
ANGLE = np.deg2rad(BEARINGS)
DIRECTIONS = np.column_stack((np.cos(ANGLE), np.sin(ANGLE), np.zeros(360)))
PLUS90 = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
MIRROR = np.diag([1, -1, 1])


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def read(p):
    return json.loads(p.read_text())


def angle_error(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def renderer():
    # Test exactly the live nested renderer without starting its training command.
    node = next(
        n
        for n in ast.parse(inspect.getsource(gate.cmd_gate3d)).body[0].body
        if isinstance(n, ast.FunctionDef) and n.name == "render"
    )
    namespace = dict(jax=jax, jnp=jnp, R=R, f=jnp.fft.rfftfreq(R.NFFT, 1 / R.FS))
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(gate.__file__), "exec"), namespace)
    return namespace["render"]


class SourceDraws:
    def __init__(self, rng):
        self.rng = rng
        self.utterance = []
        self.offset = []

    def uniform(self, lo, hi, n):
        values = self.rng.uniform(lo, hi, n)
        if (lo, hi) == (1.0, 3.0):
            self.ranges = values
        return values

    def integers(self, *args):
        v = self.rng.integers(*args)
        (self.utterance if len(args) == 1 else self.offset).append(int(v))
        return v


def fixtures():
    files = R.train_pool_files(9, 900)[600:]
    pool = R.load_pool(files, threads=1)
    assert len(pool) == 300
    rng = np.random.default_rng(999)
    arbitrary = gate._gate3d_microphones(rng, 512, 4)
    traced = SourceDraws(rng)
    dry, dist, mpe, labels, az = gate._gate3d_source_scene(traced, arbitrary, pool, R.grids())
    circle = gate._gate3d_microphones(None, 512, 4, geometry_rng=np.random.default_rng(17), continuous=True)
    eq = read(PARENT / "cpu-equivalence.json")
    assert [sha(v) for v in [dry, dist, mpe, labels, az]] == eq["original_random_arrays"]
    assert sha(traced.ranges) == eq["test_ranges"]
    with np.load(PARENT / "predictions.npz") as a:
        for k, v in [
            ("arbitrary_mics", arbitrary),
            ("circle_mics", circle),
            ("labels", labels),
            ("truth_az", az),
        ]:
            np.testing.assert_array_equal(a[k], v)
        order = a["coordinate_order"][:N]
        archived = {k: a[k][:N] for k in ("circle_correct", "circle_deranged", "arbitrary_correct")}
    # Construct Cartesian sources independently in complex polar form. Check range, signed
    # bearing, and the three class labels, including the continuous grid endpoints.
    z = traced.ranges * np.exp(1j * np.deg2rad(az))
    src = np.column_stack((z.real, z.imag, np.zeros(len(z))))
    np.testing.assert_allclose(dist, np.linalg.norm(src[:, None] - arbitrary, axis=-1), atol=2e-7, rtol=0)
    assert angle_error(np.rad2deg(np.angle(z)), az).max() < 1e-10
    independent = np.column_stack(
        (
            np.rint((np.rad2deg(np.angle(z)) + 180) / 10),
            np.full(512, 8),
            np.rint((np.abs(z) - 0.1) * 11 / 5.9),
        )
    ).astype(int)
    np.testing.assert_array_equal(independent, labels)
    rows = []
    for i, (u, o) in enumerate(zip(traced.utterance[:N], traced.offset[:N])):
        snippet = pool[u][max(0, o - R.LH + 1) : o + R.FRAME].astype("f4") / 32768
        np.testing.assert_array_equal(dry[i, -len(snippet) :], snippet)
        rows.append(dict(file=str(files[u].relative_to(R.LIBRI)), offset=o, context_sha256=sha(dry[i])))
    return dry[:N].copy(), src[:N], az[:N], circle[:N], arbitrary[:N], order, archived, rows


def diameter(m):
    return np.linalg.norm(m[:, :, None] - m[:, None, :], axis=-1).max(axis=(1, 2))


def rings(theta, c):
    a = theta[:, None] + 2 * np.pi * np.arange(c) / c
    return 0.045 * np.stack((np.cos(a), np.sin(a), np.zeros_like(a)), axis=-1)


def local_to_world(x, theta):
    v = x.copy()
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    v[:, :, 0] = x[:, :, 0] * c - x[:, :, 1] * s
    v[:, :, 1] = x[:, :, 0] * s + x[:, :, 1] * c
    return v


def geometry_cases(circle, arbitrary, order, src, az):
    theta = np.arctan2(circle[:, 0, 1], circle[:, 0, 0])
    local = rings(np.zeros(N), 4)
    ellipse = local.copy()
    ellipse[:, :, 1] *= 0.5
    tilt = local.copy()
    tilt[:, :, 1:] = local[:, :, 1, None] * np.array([np.cos(np.pi / 6), np.sin(np.pi / 6)])
    raised = circle.copy()
    raised[:, :, 2] = [0.015, -0.015, 0.015, -0.015]
    line = np.zeros_like(circle)
    line[:, :, 0] = [-0.045, -0.015, 0.015, 0.045]
    jitter = np.random.default_rng(2403).uniform(-0.003, 0.003, circle.shape)
    jitter[:, :, 2] = 0
    xy = arbitrary.copy()
    xy[:, :, 2] = 0
    scale = (0.09 / diameter(xy))[:, None, None]
    normalized = xy * scale
    # Sort cyclically from channel zero so the same physical microphones retain the same starting point.
    phase = np.arctan2(xy[:, :, 1], xy[:, :, 0])
    indices = np.argsort((phase - phase[:, :1]) % (2 * np.pi), axis=1)
    idx = np.arange(N)[:, None]
    physical = {
        "circle": circle,
        "fixed_yaw": rings(np.full(N, 0.3), 4),
        "radius035": circle * (0.035 / 0.045),
        "radius090": 2 * circle,
        "ellipse": local_to_world(ellipse, theta),
        "jitter3mm": circle + jitter - jitter.mean(axis=1, keepdims=True),
        "tilt30": local_to_world(tilt, theta),
        "heights15mm": raised,
        "line": local_to_world(line, theta),
        "ring3": rings(theta, 3),
        "ring6": rings(theta, 6),
        "arbitrary": arbitrary,
        "arbitrary_xy": xy,
        "arbitrary_xy_9cm": normalized,
        "arbitrary_3d_xy9cm": arbitrary * scale,
        "arbitrary_xy_9cm_ordered": normalized[idx, indices],
        "array_turn90": circle @ PLUS90,
    }
    for key, m in physical.items():
        yield key, m, m, src, az
    yield "coords_deranged", circle, circle[idx, order], src, az
    yield "zero_mpe", circle, None, src, az
    yield "joint_permutation", circle[idx, order], circle[idx, order], src, az
    for key, transform, labels in [
        ("world_turn90", PLUS90, (az + 270) % 360 - 180),
        ("world_mirror", MIRROR, -az),
    ]:
        yield key, circle @ transform, circle @ transform, src @ transform, labels


def physics_regression(render):
    offsets = np.array([73, 77, 79, 75])
    dist = np.asarray([offsets * 343 / R.FS], dtype="f4")
    dry = np.zeros((1, R.CTX), "f4")
    dry[0, R.LH - 1 + 1500] = 1
    w = np.asarray(render(dry, dist))[0]
    peak = np.argmax(np.abs(w), axis=0)
    expected = 1 / (4 * np.pi * dist[0])
    np.testing.assert_array_equal(peak, 1500 + offsets)
    np.testing.assert_allclose(w[peak, np.arange(4)], expected, rtol=1e-5)
    # Noncentral azimuth, multiple channel delays, known metre-to-sample conversion.
    return dict(
        integer_delays_samples=offsets.tolist(),
        observed_peak_samples=peak.tolist(),
        peak_amplitude_max_error=float(np.abs(w[peak, np.arange(4)] - expected).max()),
    )


def pair_delays(pos, m, i, j):
    d = np.linalg.norm(pos[..., None, :] - m, axis=-1)
    return (d[..., i] - d[..., j]) * (R.FS / 343.0)


def gcc(w, m, i, j):
    # PHAT on a Hann-tapered frame, 8x lag interpolation, only within the
    # physical aperture. A flat zero signal has no measured arrival direction.
    if not np.any(w):
        return None
    fft = rfft(w.astype("f8") * np.hanning(len(w))[:, None], n=4096, axis=0)
    cross = fft[:, i] * fft[:, j].conj()
    mag = np.abs(cross)
    good = (mag > mag.max(axis=0) * 1e-6) & (mag > 0)
    freq = np.fft.rfftfreq(4096, 1 / R.FS)
    good &= (freq[:, None] >= 100) & (freq[:, None] <= 7000)
    if not good.any(axis=0).all():
        return None
    cc = irfft(np.divide(cross, mag, out=np.zeros_like(cross), where=good), n=32768, axis=0)
    radius = int(np.ceil(np.linalg.norm(m[i] - m[j], axis=1).max() * R.FS / 343 * 8)) + 1
    shifts = np.arange(-radius, radius + 1)
    return shifts[np.argmax(cc[shifts % len(cc)], axis=0)] / 8.0


def observe(w, m, src, az):
    i, j = np.triu_indices(len(m), 1)
    truth = pair_delays(src, m, i, j)
    signatures = pair_delays(np.linalg.norm(src) * DIRECTIONS, m, i, j)
    residual = np.sqrt(np.mean((signatures - truth) ** 2, axis=-1))
    margin = residual[angle_error(BEARINGS, az) >= 20].min()
    measured = gcc(w, m, i, j)
    if measured is None:
        return np.nan, np.nan, margin
    bank = pair_delays(np.array([1.0, 2.0, 3.0])[:, None, None] * DIRECTIONS, m, i, j)
    loss = np.mean((bank - measured) ** 2, axis=-1)
    prediction = BEARINGS[loss.min(axis=0).argmin()]
    return prediction, np.sqrt(np.mean((measured - truth) ** 2)), margin


def stats(x):
    return dict(min=float(x.min()), median=float(np.median(x)), max=float(x.max()))


def evaluate_observer(w, m, src, az):
    raw = np.array([observe(*args) for args in zip(w, m, src, az)])
    prediction, lag, margin = raw.T
    emitted = np.isfinite(prediction)
    err = angle_error(prediction, az)
    ambiguous = margin <= 0.1
    rms = np.sqrt(np.mean(w.astype("f8") ** 2, axis=(1, 2)))
    quiet = rms < 1e-4
    hit = err <= 10

    def group(mask):
        return dict(n=int(mask.sum()), hits=int(hit[mask].sum()), measured=int((mask & emitted).sum()))

    return raw, dict(
        n=len(w),
        measured=int(emitted.sum()),
        hits=int(hit.sum()),
        mae=float(err[emitted].mean()) if emitted.any() else None,
        lag_rmse_samples=stats(lag[emitted]) if emitted.any() else None,
        separation_samples=stats(margin),
        ambiguous=group(ambiguous),
        unambiguous=group(~ambiguous),
        below_minus80dBFS=group(quiet),
        above_threshold=group(~quiet),
    )


def model_summary(logits, emb, az, base):
    grid = R.grids()[0]
    forced = logits[:, : R.NO_AZ].argmax(axis=1)
    full = logits.argmax(axis=1)
    emitted = full != R.NO_AZ
    error = angle_error(grid[forced], az)
    hit = (error <= 10) & emitted
    p = softmax(logits.astype("f8"), axis=1)
    top = np.sort(p, axis=1)
    baseline, base_emb, base_hit = base
    delta = logits.astype("f8") - baseline
    metrics = dict(
        n=len(full),
        full_hits=int(hit.sum()),
        full_acc10=100 * hit.mean(),
        forced_hits=int((error <= 10).sum()),
        forced_acc10=100 * (error <= 10).mean(),
        forced_mae=error.mean(),
        emitted=int(emitted.sum()),
        abstentions=int((~emitted).sum()),
        emitted_mae=error[emitted].mean() if emitted.any() else None,
        full_class_histogram={str(k): int(v) for k, v in zip(*np.unique(full, return_counts=True))},
        confidence=top[:, -1].mean(),
        top2_margin=(top[:, -1] - top[:, -2]).mean(),
        entropy_nats=-(p * np.log(np.maximum(p, 1e-300))).sum(1).mean(),
        az_logit_std_across_examples=logits.std(axis=0, dtype="f8").mean(),
        embedding_std_across_examples=emb.std(axis=0, dtype="f8").mean(),
        paired_gains=int((hit & ~base_hit).sum()),
        paired_losses=int((~hit & base_hit).sum()),
        forced_changes=int((forced != baseline[:, : R.NO_AZ].argmax(1)).sum()),
        mean_max_abs_logit_change=np.abs(delta).max(1).mean(),
        centered_logit_change_l2=np.linalg.norm(delta - delta.mean(1, keepdims=True), axis=1).mean(),
        max_abs_embedding_change=float(np.abs(emb - base_emb).max()),
        posterior_total_variation=(0.5 * np.abs(p - softmax(baseline.astype("f8"), axis=1)).sum(1)).mean(),
    )
    return metrics, np.stack([forced, full], axis=1)


def main():
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {14, 15} and all(d.platform == "cpu" for d in jax.devices())
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[1].lstrip("/")
    assert int((group / "memory.max").read_text()) == 6 * 2**30
    record = read(PARENT / "result.json")
    ck = PARENT / "final-params.npz"
    assert record["complete"] and record["step"] == 48000
    assert (
        R.tb.sha256(ck)
        == record["checkpoint_sha256"]
        == "c3baf150ceb4cd3b93777458dda2b210839684920cd42fd290259b9f8663ae78"
    )
    model, hp, digest = R.load_trained_model(ck)
    assert digest == record["params_digest"] and R.MIC_LAYOUT == record["config"]["layout"] == "repeat"
    utils = R.import_official()[-1]

    @jax.jit
    def infer(w, mpe):
        feats = utils.get_mag_phase_features(w, hparams=hp)
        return R.forward_logits(model, feats, mpe)

    render = renderer()
    checks = physics_regression(render)
    dry, src, az, circle, arbitrary, order, archived, rows = fixtures()
    out = dict(
        protocol_sha256=R.tb.sha256(HERE / "CONTINUOUS_PROTOCOL.md"),
        recipe_sha256=R.tb.sha256(Path(gate.__file__)),
        checkpoint_sha256=record["checkpoint_sha256"],
        params_digest=digest,
        n=N,
        cpu_affinity=[14, 15],
        speech=rows,
        physics=checks,
        arms={},
    )
    arrays = dict(original_source=src, truth_az=az, channel_order=order)
    for name, physical, metadata, world, truth in geometry_cases(circle, arbitrary, order, src, az):
        np.testing.assert_allclose(physical.mean(axis=1), 0, atol=1e-12)
        assert angle_error(np.rad2deg(np.arctan2(world[:, 1], world[:, 0])), truth).max() < 1e-10
        d = np.linalg.norm(world[:, None] - physical, axis=-1).astype("f4")
        w = np.concatenate([np.asarray(render(dry[k : k + B], d[k : k + B])) for k in range(0, N, B)])
        mpe = R.mpe_batch(metadata).astype("f4") if metadata is not None else np.zeros((N, 4, 256), "f4")
        assert np.isfinite(mpe).all() and np.isfinite(w).all()
        batches = [tuple(np.asarray(v) for v in infer(w[k : k + B], mpe[k : k + B])) for k in range(0, N, B)]
        logits, di, el, emb = [np.concatenate(col) for col in zip(*batches)]
        assert all(np.isfinite(v).all() for v in (logits, di, el, emb))
        if name == "circle":
            original = w
            grid = R.grids()[0]
            base = (
                logits,
                emb,
                (angle_error(grid[logits[:, :37].argmax(1)], truth) <= 10) & (logits.argmax(1) != 37),
            )
        metrics, pred = model_summary(logits, emb, truth, base)
        for key in ("world_turn90", "world_mirror", "coords_deranged", "zero_mpe", "joint_permutation"):
            if name == key:
                expected = (
                    original[
                        np.arange(N)[:, None, None], np.arange(R.FRAME)[None, :, None], order[:, None, :]
                    ]
                    if key == "joint_permutation"
                    else original
                )
                diff = float(np.abs(expected - w).max())
                checks[key + "_wave_max_abs_difference"] = diff
                assert diff < 1e-7
        archive_key = {
            "circle": "circle_correct",
            "arbitrary": "arbitrary_correct",
            "coords_deranged": "circle_deranged",
        }.get(name)
        if archive_key:
            metrics["archived_forced_and_full_matches"] = int(
                np.all(pred == archived[archive_key], axis=1).sum()
            )
        obs = None
        if metadata is not None:
            o, obs = evaluate_observer(w, metadata, world, truth)
            arrays[name + "__observer"] = o
        rms = np.sqrt(np.mean(w.astype("f8") ** 2, axis=(1, 2)))
        xy_sv = np.linalg.svd(physical[:, :, :2], compute_uv=False)
        geo = dict(
            diameter_m=stats(diameter(physical)),
            horizontal_smin_m=stats(xy_sv[:, 1]),
            z_span_m=stats(np.ptp(physical[:, :, 2], axis=1)),
            rms=stats(rms),
            digital_zero=int((rms == 0).sum()),
        )
        out["arms"][name] = dict(
            model=metrics, observer=obs, geometry=geo, wave_sha256=sha(w), mpe_sha256=sha(mpe)
        )
        for k, v in dict(
            az_logits=logits,
            dist_logits=di,
            el_logits=el,
            embedding=emb,
            mics=physical,
            source=world,
            predictions=pred,
            rms=rms,
        ).items():
            arrays[name + "__" + k] = v
        print(name, metrics["full_hits"], obs["hits"] if obs else None, flush=True)
    dest = HERE / "continuous-paired.npz"
    with R.atomic_output(dest, "wb") as fp:
        np.savez_compressed(fp, **arrays)
    out.update(
        archive_sha256=R.tb.sha256(dest),
        wall_seconds=time.monotonic() - started,
        cgroup_peak_bytes=int((group / "memory.peak").read_text()),
        jax=jax.__version__,
        backend=jax.default_backend(),
    )
    R.write_json(HERE / "continuous-paired.json", out)


if __name__ == "__main__":
    main()
