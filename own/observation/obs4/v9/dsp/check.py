"""Conformance, precision and CPU-only timing of the IPD feature kernel."""
import ctypes as ct
from pathlib import Path
import hashlib
import json
import platform
import subprocess
import time
import numpy as np

from inference.arrays import stream
from v9 import features as fn
from v9.model import emit, load, predict

ROOT = Path("v9/dsp")
LIB = ct.CDLL(str(ROOT / "libspatial.so"))
FORMATS = dict(f32=np.float32, i16=np.int16, i8=np.int8)
SCHEMES = {key:(key,key) for key in FORMATS}
SCHEMES.update(preview16_detail8=("i16","i8"), preview8_detail16=("i8","i16"))
KERNELS = {}
for fmt in FORMATS:
    func = getattr(LIB, "obs4_spatial_" + fmt)
    func.restype = ct.c_int
    func.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_void_p)
    KERNELS[fmt] = func


def pack(z, fmt):
    x = np.ascontiguousarray(z, dtype=np.complex64).view("f")
    if fmt == "f32":
        return x
    dtype = FORMATS[fmt]
    return np.rint(x.clip(-1, 1) * np.iinfo(dtype).max).astype(dtype)


def kernel(x, mem, top, fmt):
    n, frames, bins, pairs = x.shape
    assert (frames, pairs) == (3, 6) and bins in (5, 20)
    assert mem.shape == (n, 8, bins, 6) and top.shape == (n,)
    out = np.empty((n, 3, 8, 12), "f")
    xp, mp = pack(x, fmt), pack(mem, fmt)
    for i in range(n):
        rc = KERNELS[fmt](xp[i].ctypes.data, mp[i].ctypes.data, int(top[i]), bins,
                          out[i].ctypes.data)
        if rc:
            raise ValueError(rc)
    return out


def synthetic():
    rng = np.random.default_rng(7713)
    stats = {}
    vectors = {}
    for bins in (5, 20):
        def random_ipd(count):
            shape = (128, count, bins, 6)
            return (rng.random(shape) * np.exp(1j * rng.uniform(-np.pi, np.pi, shape))).astype("c8")
        x, mem = random_ipd(3), random_ipd(8)
        top = rng.integers(8, size=128)
        x[:2] = 0
        mem[1:3] = 0
        mem[3] = mem[3, 0]   # All eight slots exactly collinear
        mem[4, top[4]] = 0
        mem[5, top[5]] = 1.e-5j
        x[6] = 0.0009
        mem[7] = .0009j
        x[8], mem[8] = 1, 1
        ref = fn.spatial(x, mem, top)
        for fmt in FORMATS:
            hyp = kernel(x, mem, top, fmt)
            assert np.isfinite(hyp).all() and not hyp[:3, ..., 7:].any()
            assert not hyp[6:8, ..., 7:].any()
            assert np.max(abs(hyp[3, ..., 7:])) < 1e-5
            if fmt == "f32":
                np.testing.assert_allclose(hyp, ref, rtol=0, atol=1e-6)
            args = (x.ctypes.data, mem.ctypes.data, 0, bins, hyp.ctypes.data)
            for i, bad in enumerate([None, None, 8, 21, None]):
                assert KERNELS[fmt](*args[:i], bad, *args[i+1:]) == -1
            err = abs(hyp - ref)
            stats[f"{bins}_{fmt}"] = dict(max=float(err.max()), mae=float(err.mean()))
        for name, v in dict(x=x, mem=mem, top=top, ref=ref).items():
            vectors[f"{name}{bins}"] = v[:10]
    np.savez(ROOT / "vectors.npz", **vectors)
    return stats


def observed(row, head, threshold, router, timing):
    name = row["id"]
    with np.load(f"v9/cache/dev_{name}.npz") as z:
        p = z["p"]
        common, scout, space = (z[k].astype("f") for k in ("common", "scout", "space"))
    a = router.choose(scout)[0]
    q = predict(head, common, space[np.arange(len(a)), a], p)
    hyp = emit(p, q, threshold)
    history = fn.History()
    start = 0
    stats = {fmt: dict(blocks=0, features=0, abs_sum=0., max=0., diff_gate=0, diff_group=0,
                       diff_bits=0, diff_frames=0, max_q=0.) for fmt in SCHEMES}
    def round16(x):
        return x.astype("f2").astype("f")
    for x in stream(row, blocks=64):
        n = len(x)
        sl = slice(start, start+n)
        z, moments, _ = fn.preview(x)
        top = p[sl].mean(1).argmax(-1)
        ids = np.argsort(-p[sl].mean(1), axis=1)[:, :3]
        mem = np.empty((n, *history.m.shape), "c8")
        for i in range(n):
            mem[i] = history.m
            # Enrollment of the IPD memory is independent of voice and PhaseCoder embeddings.
            history.update(p[start+i], np.zeros(192, "f"), np.zeros(256, "f"), moments[i])
        probes = [(moments[:, g, :, ::4], mem[:, g, :, ::4], top) for g in [0, 1]]
        probes += [(fn.detailed(x, z, g), mem[:, g], top) for g in [0, 1]]
        refs = [fn.spatial(*probe) for probe in probes]
        if not timing and start >= 128:
            timing.extend((xp[0].copy(), m[0].copy(), int(t[0])) for xp, m, t in probes[:3])
        computed = {}
        for fmt, s in stats.items():
            outputs = []
            for i, (v, ref) in enumerate(zip(probes, refs)):
                mode = SCHEMES[fmt][i//2]
                if (mode, i) not in computed:
                    computed[mode, i] = kernel(*v, mode)
                out = computed[mode, i]
                if fmt == "f32":
                    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-6)
                err = abs(out - ref)
                s["features"] += err.size
                s["abs_sum"] += float(err.sum(dtype="d"))
                s["max"] = max(s["max"], float(err.max()))
                s["diff_gate"] += int((err[..., 11] > 1e-6).sum())
                outputs.append(out)
            new_scout = scout[sl].copy()
            for g in [0, 1]:
                v = outputs[g].mean(1)[np.arange(n)[:, None], ids].reshape(n, -1)
                new_scout[:, g, 64:] = round16(v)
                v0 = refs[g].mean(1)[np.arange(n)[:, None], ids].reshape(n, -1)
                np.testing.assert_array_equal(round16(v0), scout[sl, g, 64:])
                np.testing.assert_array_equal(round16(refs[g+2]), space[sl, g])
            act = router.choose(new_scout)[0]
            precise = np.stack(outputs[2:], axis=1)[np.arange(n), act]
            prob = predict(head, common[sl], round16(precise), p[sl])
            pred = emit(p[sl], prob, threshold)
            s["blocks"] += n
            s["diff_group"] += int((act != a[sl]).sum())
            s["diff_bits"] += int((pred != hyp[sl]).sum())
            s["diff_frames"] += int((pred != hyp[sl]).any(-1).sum())
            s["max_q"] = max(s["max_q"], float(abs(prob - q[sl]).max()))
        start += n
    assert start == len(a)
    return stats


def benchmark(vectors):
    results = {}
    for fmt, (preview, detail) in SCHEMES.items():
        modes = (preview, preview, detail)
        data = [(pack(x, mode), pack(m, mode), t, len(x[0]), np.empty((3, 8, 12), "f"))
                for (x, m, t), mode in zip(vectors, modes)]
        calls = [(KERNELS[mode], (x.ctypes.data, m.ctypes.data, t, f, out.ctypes.data))
                 for (x, m, t, f, out), mode in zip(data, modes)]
        samples = []
        for i in range(5200):
            start = time.perf_counter_ns()
            for kernel_func, args in calls:
                kernel_func(*args)
            if i >= 200:
                samples.append(time.perf_counter_ns()-start)
        results[fmt] = dict(p50_p95_p99_us=(np.percentile(samples,[50,95,99])/1000).tolist(),
                            input_bytes=sum(x.nbytes + m.nbytes for x,m,_,_,_ in data),
                            output_bytes=sum(out.nbytes for *_,out in data))
    return results


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    head, sel = load("all13")
    router, _ = load("route13")
    observed_stats = {}
    vectors = []
    results = dict(host=platform.machine(), cc=subprocess.check_output(["cc","--version"], text=True).splitlines()[0],
                   synthetic=synthetic(), observed=observed_stats, sha256={})
    for path in ["v9/features.py", "v9/model.py", "v9/configs/dev.json", "v9/ckpt/all13.pt",
                 "v9/ckpt/route13.pt", "v9/dsp/spatial.c", "v9/dsp/spatial.h", "v9/dsp/check.py", "v9/dsp/check.sh"]:
        results["sha256"][path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    for row in json.load(open("v9/configs/dev.json")):
        observed_stats[row["id"]] = observed(row, head, sel["threshold"], router, vectors)
        print(row["id"], observed_stats[row["id"]]["f32"])
    results["bench"] = benchmark(vectors)
    results["totals"] = {}
    for fmt in SCHEMES:
        total = {}
        for k in next(iter(observed_stats.values()))[fmt]:
            op = max if k.startswith("max") else sum
            total[k] = op(v[fmt][k] for v in observed_stats.values())
        total["mae"] = total["abs_sum"]/total["features"]
        results["totals"][fmt] = total
    assert results["totals"]["f32"]["diff_group"] == 0
    assert results["totals"]["f32"]["diff_bits"] == 0
    print(results["totals"], results["bench"])
    (ROOT/"results.json").write_text(json.dumps(results, indent=2)+"\n")
