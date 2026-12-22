"""Procedural, deterministic multichannel scenes, including reconstructible individual microphone images."""

import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import oaconvolve

RAW = Path("results/raw")


def manifest(kind, split):
    return [
        json.loads(l)
        for l in Path(f"data/splits/{kind}_{split}.jsonl").read_text().splitlines()
    ]


def ring(n, r):
    a = np.arange(n) * 2 * np.pi / n
    return np.stack([r * np.cos(a), r * np.sin(a), a * 0], 1).astype("f")


def response(xyz, room, az, rng, rt):
    center = room * 0.5
    theta = np.deg2rad(az)
    s = center + rng.uniform(0.75, 1.65) * np.array([np.cos(theta), np.sin(theta), 0])
    # first-order specular reflections and sparse exponentially damped plane waves
    imgs = np.concatenate(
        [s[None], s - 2 * np.eye(3) * s, s + 2 * np.eye(3) * (room - s)]
    )
    dist = np.linalg.norm(imgs[:, None, :] - center - xyz, axis=2)
    gains = np.array([1] + [0.63] * 6)[:, None] * dist[0, 0] / dist
    angle = rng.random(64) * 2 * np.pi
    d = rng.uniform(0.021, 0.16, (64, 1))
    tail = d - np.stack([np.cos(angle), np.sin(angle)], 1) @ xyz[:, :2].T / 343
    delay = np.r_[dist / 343, tail] * 16000
    weight = np.r_[
        gains,
        rng.normal(size=(64, 1)) * 0.15 * np.exp(-6.91 * d / rt) * np.ones_like(tail),
    ]
    idx = np.floor(delay).astype(int)[..., None] + np.arange(-8, 9)
    vals = weight[..., None] * np.sinc(idx - delay[..., None]) * np.hanning(17)
    h = np.zeros((2688, len(xyz)), np.float32)
    np.add.at(h, (idx, np.arange(len(xyz))[None, :, None]), vals)
    return h


def render(row, images=False, *, fixed_gain=False, reference=0):
    """V15 opts into fixed source and array gains. Preserve older scene recipes by default."""
    rng = np.random.default_rng(row["seed"])
    room = rng.uniform([4, 4, 2.5], [9, 8, 4])
    xyz = ring(8, row["radius"])
    a = rng.uniform(0, 360)
    az = np.array([a, (a + rng.choice([-1, 1]) * rng.uniform(3, 180)) % 360])
    gap = rng.uniform(0, 30)
    snr = rng.uniform(5, 40)
    rt = rng.uniform(0.18, 0.95)
    n = 92160
    # first two solo turns establish identity, followed by controlled intrusion or silence
    end = int(rng.choice([12, 20, 35, 60, 90, 160, 255, 310]))
    start = int(rng.integers(230, 561 - end))
    masks = np.zeros((576, 2), bool)
    masks[10:100, 0] = True
    masks[105:200, 1] = True
    masks[220:565, 0] = True
    masks[start : start + end, 1] = True
    if rng.random() < 0.15:
        masks[:200, 1] = False
    if rng.random() < 0.14:
        masks[200:, 1] = False
    if rng.random() < 0.08:
        masks[200:, 0] = False
    sources = []
    offsets = []
    for k, p in enumerate(row["paths"]):
        offset = int(rng.integers(sf.info(p).frames - n + 1))
        offsets.append(offset)
        v, sr = sf.read(p, start=offset, frames=n, dtype="float32")
        assert sr == 16000 and len(v) == n
        v /= 0.05 if fixed_gain else max(1e-5, np.std(v))
        v *= np.repeat(masks[:, k], 160)
        if k:
            v[32000:] *= 10 ** (-gap / 20)
        image = oaconvolve(v[:, None], response(xyz, room, az[k], rng, rt), axes=0)[:n]
        sources.append(image)
    # direct + reverberant source power, exclude trailing reverberation from labels
    power = np.stack([(v[:, reference].reshape(-1, 160) ** 2).mean(1) for v in sources], 1)
    y = masks & (power > np.max(power, axis=0) * 1e-5)
    x = (
        sources[0]
        + sources[1]
        + rng.standard_normal((n, 8), dtype="f") * np.float32(10 ** (-snr / 20))
    )
    scale = 0.05 if fixed_gain else 0.85 / max(abs(x).max(), 0.1)
    result = dict(
        x=x * scale,
        xyz=xyz,
        y=y,
        az=az,
        power=power,
        gap=gap,
        snr=snr,
        rt=rt,
        room=room,
        duration=end,
        offsets=offsets,
    )
    if images:
        result["images"] = np.array(sources) * scale
    return result


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def atomic(path, **arrays):
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def shard(job):
    split, i, rows, mode = job
    path = RAW / f"{mode}_{split}_{i:04}.npz"
    if path.exists():
        return i
    if mode == "audio":
        batch = stack([render(r) for r in rows])
    else:
        from models.spatial import observe

        def features(r):
            s = render(r)
            features = observe(s.pop("x").reshape(-1, 3840, 8), s["xyz"])
            return dict(**s, features=features)

        batch = stack([features(r) for r in rows])
    atomic(path, **batch)
    return i


if __name__ == "__main__":
    mode = sys.argv[1]
    jobs = []
    for split, n in (
        [("dev", 8), ("train", 32), ("test", 24)]
        if mode == "audio"
        else [("dev", 24), ("train", 512), ("test", 24)]
    ):
        rows = manifest("synth", split)
        jobs.extend((split, i, rows[i * 16 : i * 16 + 16], mode) for i in range(n))
    t = time.time()
    with Pool(int(sys.argv[2])) as p:
        for j, _ in enumerate(p.imap_unordered(shard, jobs)):
            if j % 8 == 0:
                print(j + 1, len(jobs), time.time() - t, flush=True)
