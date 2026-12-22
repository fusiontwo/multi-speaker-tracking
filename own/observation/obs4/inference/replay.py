"""Replay from immutable PCM-derived caches only. No annotations or score-dependent assignment here."""

from pathlib import Path
from data.scenes import RAW, atomic
from training.features import inputs
from training.fusion import versions
from models.policy import *
import json

LOCK = json.load(open("configs/locked.json"))
BEST = json.load(open("configs/best_action.json"))["best"]


def get_cache(name):
    syn = name.startswith(("train_", "dev_", "test_", "confirm_", "stress_"))
    prefix = name.startswith("prefix_")
    src = name.removeprefix("prefix_")
    ac = np.load(RAW / ("nemo_N01_0.32.npz" if name == "N01" else f"ac_{name}.npz"))
    pc = np.load(RAW / (("pc_" if syn else "array_") + src + ".npz"))
    p = ac["p"].reshape(-1, 8)
    p = np.pad(p, ((0, -len(p) % 24), (0, 0))).reshape(-1, 24, 8)
    n = len(p)
    with np.load(RAW / ("choices_" + ("audio_" if syn else "") + src + ".npz")) as f:
        ch = {k: f[k][:n] for k in f.files}

    def avg(k):
        d = ac[k].reshape(-1, ac[k].shape[-1]).astype("f")
        if len(d) == n:
            return d
        return np.pad(d, ((0, -len(d) % 24), (0, 0))).reshape(n, 24, -1).mean(1)

    h, act = avg("h"), avg("activity")
    az = pc["az"].reshape(-1, 38)[:n].astype("f")
    mean = pc["mean"].reshape(-1, 5, 256)[:n].astype("f")
    if syn:
        with np.load(RAW / f"maps_{name}.npz") as f:
            maps = f["features"].reshape(-1, 36, 10)
    else:
        maps = pc["adaptive"][:n]
    ac.close()
    pc.close()
    spans = [slice(i, i + 24) for i in range(0, n, 24)] if syn else [slice(None)]

    def combine(f):
        out = [f(i) for i in spans]
        return {k: np.concatenate([v[k] for v in out]) for k in out[0]}

    common = combine(
        lambda i: State().common(p[i], h[i], act[i], az[i], mean[i, 3], ch["scout"][i])
    )

    def fields(x, raw=False):
        return combine(
            lambda i: inputs(
                dict(p=p[i], h=h[i], activity=act[i]),
                dict(mean=mean[i], az=az[i]),
                x[i],
                raw,
            )
        )

    return (
        common,
        ch,
        fields(maps),
        fields(maps, True),
        fields(ch["a"]),
        fields(ch["allch"]),
    )


def apply(common, ch, a):
    # Access only the selected map for the fine branch, for CPU cache replay.
    p = common["p"]
    hyp = p >= 0.5
    q = np.zeros_like(p)
    loc = np.zeros((len(p), 36), "f")
    for j in np.unique(a):
        if j < 0:
            continue
        rows = np.flatnonzero(a == j)
        sub = {k: v[rows] for k, v in common.items()}
        hyp[rows], q[rows], loc[rows] = intervene(sub, ch["ab"[j // 2]][rows], j % 2)
    return hyp, q, loc


def replay(name):
    c, ch, feat, raw, fixed, allch = get_cache(name)
    p = c["p"]
    n = len(p)
    pred = {"nemotron": p >= 0.5, "tuned": p >= LOCK["posterior"][1]}
    diag = {
        "p": p,
        "scout": c["obs"][:, :18],
        "slot": c["slot"][:, :, 9:],
        "az": c["ctx"][:, 198:236],
    }
    for variant, seed in versions() + [("allch", 13)]:
        f = {"raw": raw, "fixed": fixed, "allch": allch}.get(variant, feat)
        m, t = load_head(f"{variant}_{seed}" if variant != "allch" else "full_13")
        q = posterior(m, f["g"], f["s"], p)
        key = variant if seed == 13 else f"{variant}_{seed}"
        if key == "no_damage":
            key = "no_damage_loss"
        pred[key] = corrected(p, q, t)
        if key in ("full", "acoustic", "attention", "efficient"):
            diag["scores_" + key] = q.astype("f2")
    diag["full_loc"] = feat["loc"].astype("f2")
    for key in LOCK["policies"]:
        pol, floor = load_policy(key)
        a, u, risk, miss = route(pol, c, floor=floor)
        hyp, q, loc = apply(c, ch, a)
        pred[key] = hyp
        diag[key + "_a"] = a.astype("i1")
        if key == "m5_13":
            diag.update(
                utility=u,
                rates=risk,
                miss=miss,
                selected_loc=loc.astype("f2"),
                selected_q=q.astype("f2"),
            )
            choices = {
                "best_fixed_same_gate": np.where(a < 0, -1, BEST),
                "same_groupB": np.where(a < 0, -1, 2 + a % 2),
                "same_mode": np.where(a < 0, -1, a // 2 * 2),
                "same_random": np.where(
                    a < 0, -1, np.random.default_rng(111).integers(4, size=n)
                ),
                "same_energy": np.where(
                    a < 0, -1, 2 * c["obs"][:, [0, 9]].argmax(1) + a % 2
                ),
                "same_coherence": np.where(
                    a < 0, -1, 2 * c["obs"][:, [3, 12]].argmax(1) + a % 2
                ),
            }
            for mode in ["no_damage", "no_false", "no_cost", "quality"]:
                choices[mode] = route(pol, c, mode, floor)[0]
            for mode, v in choices.items():
                pred[mode] = apply(c, ch, v)[0]
        if key.endswith("_13"):
            pred[key + "_force"] = apply(c, ch, u.argmax(1))[0]
    for i in range(4):
        pred["fixed_action" + str(i)] = apply(c, ch, np.full(n, i))[0]
    return pred, diag


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        outputs, diag = replay(name)
        atomic(
            RAW / f"evidence_{name}.npz",
            **diag,
            **{"prediction_" + k: np.packbits(v, axis=2) for k, v in outputs.items()},
        )
