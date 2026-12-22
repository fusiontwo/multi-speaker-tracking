"""Teacher labels from all paired actions. Evaluation keeps a fixed baseline identity assignment."""

from models.policy import *
from training.features import annotation, match
from data.scenes import RAW, atomic, manifest
import time, json


def load(name):
    ac = np.load(RAW / ("nemo_N01_0.32.npz" if name == "N01" else f"ac_{name}.npz"))
    syn = name.startswith(("train_", "dev_", "test_", "confirm_"))
    pc = np.load(RAW / (("pc_" if syn else "array_") + name + ".npz"))
    ch = dict(np.load(RAW / ("choices_" + ("audio_" if syn else "") + name + ".npz")))
    p = ac["p"].reshape(-1, 8)
    p = np.pad(p, ((0, -len(p) % 24), (0, 0))).reshape(-1, 24, 8)

    def means(k):
        d = ac[k].reshape(-1, ac[k].shape[-1]).astype("f")
        if len(d) == len(p):
            return d
        return np.pad(d, ((0, -len(d) % 24), (0, 0))).reshape(len(p), 24, -1).mean(1)

    arr = [
        p,
        means("h"),
        means("activity"),
        pc["az"].reshape(-1, 38).astype("f"),
        pc["mean"].reshape(-1, 5, 256)[:, 3].astype("f"),
        ch["scout"],
    ]
    out = (
        [State().common(*(v[b : b + 24] for v in arr)) for b in range(0, len(p), 24)]
        if syn
        else [State().common(*arr)]
    )
    ac.close()
    pc.close()
    return {k: np.concatenate([u[k] for u in out]) for k in out[0]}, ch


def targets(common, ch, y, valid):
    base = common["p"] >= 0.5
    n = len(base)
    clean = (y == base).all(2)
    missing = (y & ~base).any(2)
    rank = np.argsort(-common["p"].mean(1), axis=1)
    rank = np.argsort(rank, axis=1)
    labels = []
    diff = []
    for a in range(4):
        hyp, q, loc = intervene(common, ch["ab"[a // 2]], a % 2)
        add = hyp & ~base
        rec = (add & y).any(2)
        fp = (add & ~y).any(2)
        damage = clean & fp
        extra = add.any(2) & (base.sum(2) >= y.sum(2))
        conf = fp & ~extra
        l = np.stack([rec, damage, fp, extra, conf], 2)
        labels.append((l * valid[:, :, None]).mean(1))
        u = (rec.astype("f") - extra - 0.25 * damage - 0.12 * fp) * valid
        # Separate marginal effect of an addition to ranks 1, 2, 3 and the remaining tail
        diff.append(
            np.stack(
                [
                    (u * (add & (np.minimum(rank, 3) == i)[:, None]).any(2)).mean(1)
                    for i in range(4)
                ],
                1,
            )
        )
    return dict(
        obs=common["obs"],
        risk=(missing * valid).mean(1),
        rates=np.stack(labels, 1),
        utility=np.stack(diff, 1),
    )


def build(split, typ):
    path = RAW / f"teacher_{typ}_{split}.npz"
    if path.exists():
        return dict(np.load(path))
    rows = []
    for r in (
        range(32 if split == "train" else 8)
        if typ == "synth"
        else manifest("real", split)
    ):
        name = f"{split}_{r:04}" if typ == "synth" else r["id"]
        c, ch = load(name)
        p = c["p"].reshape(-1, 8)
        if typ == "synth":
            ys = np.load(RAW / f"audio_{name}.npz")["y"]
            y = np.concatenate(
                [match(yr, pr >= 0.5)[0] for yr, pr in zip(ys, p.reshape(16, 576, 8))]
            )
        else:
            ref = annotation(r)[0]
            y = match(ref, p[: len(ref)] >= 0.5)[0]
        v = (np.arange(len(p)) < len(y)).reshape(-1, 24)
        y = np.pad(y, ((0, len(p) - len(y)), (0, 0))).reshape(-1, 24, 8)
        rows.append(targets(c, ch, y, v))
    d = {k: np.concatenate([u[k] for u in rows]).astype("f") for k in rows[0]}
    atomic(path, **d)
    return d


if __name__ == "__main__":
    for split in ("train", "dev"):
        for typ in ("real", "synth"):
            d = build(split, typ)
            print(
                split,
                typ,
                d["obs"].shape,
                d["rates"].mean(0),
                d["utility"].sum(2).max(1).mean(),
                flush=True,
            )
