"""Numerical parity, quantization sensitivity and host CPU cost on fixed audio blocks."""

from pathlib import Path
import ctypes as c
import json
import time
import numpy as np
import soundfile as sf
from scipy.fft import rfft
from models.spatial import select, groups, F
from scout import Scout, native, quantize, Result

OUT = Path("deployment")


def dataset(m):
    if m == 7:
        row = json.loads(
            Path("data/splits/real_train.jsonl").read_text().splitlines()[0]
        )
        paths = row["paths"]
    elif m == 16:
        paths = sorted(
            Path(
                "../../../uma16-data-gen/data/N01_2026-11-25/episodes/A1/unzipped_16channel"
            ).glob("*.wav")
        )
    else:
        x = np.load("results/raw/audio_train_0000.npz")["x"]
        return x[:8].reshape(-1, 3840, m)
    assert len(paths) == m
    return np.stack(
        [
            sf.read(p, dtype="float32", start=16000 * 20, frames=192 * 3840)[0]
            for p in paths
        ],
        1,
    ).reshape(-1, 3840, m)


def reference(x):
    m = x.shape[-1]
    g = groups(m, 4)
    z = x.reshape(len(x), 15, 256, m)[:, [1, 6, 9, 13]]
    z = rfft(z * np.hanning(256).astype("f")[None, None, :, None], axis=2)[:, :, F[::3]]
    z = z / np.sqrt((abs(z) ** 2).sum(1, keepdims=True) + 1e-13)
    corr = (z[:, :, :, g] * z[:, :, :, np.roll(g, 1, axis=1)].conj()).sum(1)
    rho = (abs(corr) ** 2).clip(0, 1)
    scores = (rho * (1 - rho)).mean((1, 3))
    indices = select(x, 4, "adaptive")
    np.testing.assert_array_equal(g[scores.argmax(1)], indices)
    return indices, scores


def report(ref, hyp):
    r, expected = ref
    h, actual = hyp
    delta = abs(expected - actual)
    differences = (r != h).any(1)
    margin = np.sort(expected, axis=1)[:, -1] - np.sort(expected, axis=1)[:, -2]
    return dict(
        blocks=len(h),
        max_score_delta=float(delta.max()),
        mean_score_delta=float(delta.mean()),
        mismatches=int(differences.sum()),
        agreement=float(1 - differences.mean()),
        max_margin_at_mismatch=float(margin[differences].max(initial=0)),
    )


def speed(s, x):
    pcm = quantize(x, s.fmt)
    out = Result()
    t = []
    for rep in range(6):
        for b in pcm:
            ptr = b.ctypes.data
            a = time.perf_counter_ns()
            rc = native.scout_block(s.bank, s.fmt, ptr, 3840, x.shape[-1], c.byref(out))
            dt = time.perf_counter_ns() - a
            assert rc == 0
            if rep:
                t.append(dt)
    return dict(
        calls=len(t),
        p50_p95_p99_us=np.percentile(np.array(t) / 1000, [50, 95, 99]).tolist(),
        max_us=max(t) / 1e3,
        over_240ms=int((np.array(t) > 240_000_000).sum()),
    )


def ring_test(s, x):
    m = x.shape[-1]
    a = quantize(x, s.fmt)
    out = Result()
    ring = np.zeros_like(a[0])
    cursor = c.c_uint(0)
    assert native.scout_block(s.bank, s.fmt, a.ctypes.data, 3839, m, c.byref(out)) < 0
    assert native.scout_block(s.bank, s.fmt, a.ctypes.data, 3840, 9, c.byref(out)) < 0
    idx, scores = s.run(x)
    times = []
    for i, block in enumerate(a):
        for j, chunk in enumerate(block.reshape(24, 160, m)):
            before = time.perf_counter_ns()
            ready = native.scout_push10(
                s.bank,
                chunk.ctypes.data,
                m,
                ring.ctypes.data,
                c.byref(cursor),
                c.byref(out),
            )
            dt = time.perf_counter_ns() - before
            assert ready == int(j == 23)
            if j == 23:
                times.append(dt)
        assert cursor.value == 0
        np.testing.assert_array_equal(block, ring)
        np.testing.assert_array_equal(idx[i], out.mic)
        np.testing.assert_array_equal(scores[i], list(out.score)[: out.candidates])
    return dict(
        callbacks=len(x) * 24,
        ring_bytes=ring.nbytes,
        complete_callback_us=np.percentile(
            np.array(times) / 1000, [50, 95, 99]
        ).tolist(),
        miss_10ms=int((np.array(times) > 10_000_000).sum()),
    )


def scaled(s, x, ref):
    native.scout_scale.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int]
    m = x.shape[-1]
    pcm = np.ascontiguousarray(x, dtype="f")
    buf = np.empty((3840, m), dtype=np.int16 if s.fmt == 1 else np.int8)
    exponents = []
    selected = []
    scores = []
    times = []
    out = Result()
    for block in pcm:
        t = time.perf_counter_ns()
        exponent = native.scout_scale(block.ctypes.data, buf.ctypes.data, m, s.fmt)
        assert 0 <= exponent <= 20
        assert (
            native.scout_block(s.bank, s.fmt, buf.ctypes.data, 3840, m, c.byref(out))
            == 0
        )
        times.append(time.perf_counter_ns() - t)
        np.testing.assert_array_equal(
            buf, quantize(block * np.float32(2**exponent), s.fmt)
        )
        exponents.append(exponent)
        selected.append(list(out.mic))
        scores.append(list(out.score)[: out.candidates])
    result = report(ref, (np.array(selected), np.array(scores)))
    result.update(
        min_exponent=min(exponents),
        max_exponent=max(exponents),
        p_us=np.percentile(np.array(times) / 1000, [50, 95, 99]).tolist(),
    )
    return result


def features(x):
    from models.scout import scout

    ref = scout(x)
    result = {}
    for mode, fmt, scale in [
        ("fp32", 0, False),
        ("q15", 1, False),
        ("scaled_q15", 1, True),
        ("scaled_q7", 2, True),
    ]:
        api = Scout(fmt)
        pred = api.features(x, scale)
        diff = abs(pred - ref)
        assert np.isfinite(pred).all()
        if mode == "fp32":
            np.testing.assert_allclose(pred, ref, atol=1e-4, rtol=2e-5)
        timings = []
        for block in x:
            t = time.perf_counter_ns()
            api.features(block[None], scale)
            timings.append(time.perf_counter_ns() - t)
        result[mode] = dict(
            mean_abs_delta_by_feature=diff.mean((0, 1)).tolist(),
            max_abs_delta_by_feature=diff.max((0, 1)).tolist(),
            wrapper_us=np.percentile(np.array(timings) / 1e3, [50, 95, 99]).tolist(),
        )
    return result


def main():
    fp, q15, q7 = [Scout(i) for i in range(3)]
    summary = {}
    vectors = {}
    rng = np.random.default_rng(1345)
    for m in [7, 8, 16]:
        a = dataset(m)
        assert a.shape == (192, 3840, m) and np.isfinite(a).all()
        ref = reference(a)
        y = fp.run(a)
        measurements = {
            "policy": features(a),
            "scaled_q15": scaled(q15, a, ref),
            "scaled_q7": scaled(q7, a, ref),
            "fp32": report(ref, y),
            "fp16_storage": report(ref, fp.run(a.astype("f2").astype("f"))),
            "q15": report(ref, q15.run(a)),
            "q7": report(ref, q7.run(a)),
            "timing": {str(s.fmt): speed(s, a) for s in [fp, q15, q7]},
            "ring": ring_test(q15, a),
        }
        assert measurements["fp32"]["max_score_delta"] < 5e-5
        assert measurements["fp32"]["max_margin_at_mismatch"] < 1e-4
        x = rng.standard_normal((5, 3840, m), dtype="f")
        x[0] = 0
        x[1, :, 0] = 0
        x[2] = np.clip(x[2], -1, 1)
        x[3] *= 1e-6
        x[4] = np.linspace(-1, 1, 3840, dtype="f")[:, None]
        idx, expected = reference(x)
        from models.scout import scout

        vectors[f"policy_{m}"] = scout(x)
        vectors[f"policy_C_{m}"] = fp.features(x)
        vectors[f"pcm_{m}"] = x
        vectors[f"indices_{m}"] = idx
        vectors[f"scores_{m}"] = expected
        for s in [fp, q15, q7]:
            observed = s.run(x)
            assert np.isfinite(observed[1]).all()
            assert np.all(observed[0][0] == groups(m, 4)[0])
            vectors[f"indices_C_{m}_{s.fmt}"] = observed[0]
            vectors[f"scores_C_{m}_{s.fmt}"] = observed[1]
        measurements["stress_fp32"] = report((idx, expected), fp.run(x))
        summary[m] = measurements
        print(m, measurements, flush=True)
    np.savez(OUT / "vectors.npz", **vectors)
    (OUT / "measurements.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
