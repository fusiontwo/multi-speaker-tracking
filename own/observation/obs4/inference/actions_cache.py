"""Exhaustive generation for training and diagnostics. Selection occurs in models/policy.py."""

from inference.arrays import records, stream, array
from inference.physical import pcm
from data.scenes import RAW, atomic
from models.spatial import groups, observe, bank, spectrum, directional
from models.scout import scout
import time, json, numpy as np, sys
from multiprocessing import Pool


def cache(row):
    name = row["id"]
    path = RAW / f"choices_{name}.npz"
    if path.exists():
        return
    parts = []
    if name.startswith("audio"):
        with np.load(RAW / (name + ".npz")) as a:
            it = [(x.reshape(-1, 3840, 8), xyz) for x, xyz in zip(a["x"], a["xyz"])]
    else:
        it = (
            (x, array(x.shape[2])) for x in (pcm(row) if name == "N11" else stream(row))
        )
    for x, xyz in it:
        m = x.shape[2]
        dist = 0.3 if m == 16 else 2.0
        g = groups(m, 4)
        d = {"scout": scout(x)}
        for label, ix in [("a", g[0]), ("b", g[1]), ("allch", np.arange(m))]:
            d[label] = directional(spectrum(x[:, :, ix]), bank(xyz[ix], dist)).astype(
                "f2"
            )
        parts.append(d)
    atomic(path, **{k: np.concatenate([d[k] for d in parts]) for k in parts[0]})
    print(name, time.time() - t, flush=True)


if __name__ == "__main__":
    t = time.time()
    jobs = []
    for s, n in [("train", 32), ("dev", 8), ("test", 24)]:
        jobs += [{"id": f"audio_{s}_{i:04}"} for i in range(n)]
        if s == "test":
            jobs += records("n01") + [json.load(open("data/manifests/N11.json"))]
        jobs += records(s)
    with Pool(4) as p:
        p.map(cache, jobs, chunksize=1)
