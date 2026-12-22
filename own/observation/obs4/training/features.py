"""Build compact features. Reference origin is separated from feature computation."""

import numpy as np, json, torch, soundfile as sf
from scipy.optimize import linear_sum_assignment
from models.recovery import spatial_model, encode, Memory
from models.spatial import observe
from data.scenes import RAW, atomic, manifest
from functools import lru_cache


@lru_cache(None)
def get(raw):
    return spatial_model(raw)


def match(y, hyp):
    a, b = linear_sum_assignment(-(y.astype("f").T @ hyp.astype("f")))
    mapped = np.zeros((len(y), hyp.shape[1]), bool)
    mapped[:, b] = y[:, a]
    return mapped, a, b


def annotation(r):
    n = (sf.info(r["paths"][0]).frames + 159) // 160
    ids = r["spk"]
    y = np.zeros((n, len(ids)), bool)
    path = r["annot"]
    if path.endswith("json"):
        rows = [
            (e["start_time"], e["end_time"], e["speaker_id"])
            for e in json.load(open(path))
        ]
    else:
        rows = [
            (float(t[3]), float(t[3]) + float(t[4]), t[7])
            for t in (l.split() for l in open(path))
            if t
        ]
    for a, b, k in rows:
        y[
            max(0, int(np.ceil(a * 100 - 0.5))) : int(np.ceil(b * 100 - 0.5)),
            ids.index(k),
        ] = 1
    return y, rows


def inputs(ac, pc, maps, raw=False):
    p = ac["p"].reshape(-1, 24, 8).astype("f")
    h = ac["h"].astype("f")
    act = ac["activity"].astype("f")
    if h.shape[0] != len(p):
        h = np.pad(h, ((0, 24 * len(p) - len(h)), (0, 0))).reshape(-1, 24, 192).mean(1)
        act = (
            np.pad(act, ((0, 24 * len(p) - len(act)), (0, 0)))
            .reshape(-1, 24, 3)
            .mean(1)
        )
    g, s, loc = encode(
        p,
        h,
        act,
        pc["mean"][:, 3].astype("f"),
        pc["az"].astype("f"),
        maps,
        get(raw),
        Memory(),
    )
    assert np.isfinite(g).all() and np.isfinite(s).all()
    return dict(g=g, s=s, p=p, loc=loc)


def recording(id, variant="adaptive"):
    with np.load(RAW / f"array_{id}.npz") as pc:
        with np.load(
            RAW / ("nemo_N01_0.32.npz" if id == "N01" else f"ac_{id}.npz")
        ) as data:
            ac = {k: data[k] for k in ["p", "activity", "h"]}
            if id == "N01":
                ac["p"] = np.pad(ac["p"], ((0, -len(ac["p"]) % 24), (0, 0)))
            return inputs(
                ac,
                pc,
                pc["fixed" if variant == "fixed" else "adaptive"],
                variant == "raw",
            )


def synth(split, i, variant="adaptive"):
    with (
        np.load(RAW / f"ac_{split}_{i:04}.npz") as ac,
        np.load(RAW / f"pc_{split}_{i:04}.npz") as pc,
        np.load(RAW / f"maps_{split}_{i:04}.npz") as d,
    ):
        x = {k: ac[k] for k in ["p", "h", "activity"]}
        t = {k: pc[k] for k in ["mean", "az"]}
        maps = d["features"]
        if variant == "fixed":
            with np.load(RAW / f"audio_{split}_{i:04}.npz") as a:
                maps = np.stack(
                    [
                        observe(w.reshape(-1, 3840, 8), g, method="fixed")
                        for w, g in zip(a["x"], a["xyz"])
                    ]
                )
        result = [
            inputs(
                {k: v[j] for k, v in x.items()},
                {k: v[j] for k, v in t.items()},
                maps[j],
                variant == "raw",
            )
            for j in range(16)
        ]
        return result, d["y"]


def labels(feat, y):
    p = feat["p"].reshape(-1, 8)
    ym, _, _ = match(y, p[: len(y)] >= 0.5)
    valid = np.arange(len(p)) < len(y)
    ym = np.pad(ym, ((0, len(p) - len(y)), (0, 0)))
    return dict(**feat, y=ym.reshape(-1, 24, 8), valid=valid.reshape(-1, 24))


def train_data(split, typ, variant):
    path = RAW / f"features_{typ}_{split}_{variant}.npz"
    if path.exists():
        return dict(np.load(path))
    if typ == "real":
        rows = [
            labels(recording(r["id"], variant), annotation(r)[0])
            for r in manifest("real", split)
        ]
    else:
        rows = []
        for i in range(dict(train=32, dev=8)[split]):
            items, targets = synth(split, i, variant)
            rows.extend(labels(f, y) for f, y in zip(items, targets))
    out = {k: np.concatenate([d[k] for d in rows]) for k in rows[0]}
    atomic(path, **out)
    return out


if __name__ == "__main__":
    for v in ["adaptive", "raw", "fixed"]:
        for s in ["train", "dev"]:
            for typ in ["synth", "real"]:
                a = train_data(s, typ, v)
                print(v, s, typ, len(a["g"]), a["y"].sum(), flush=True)
