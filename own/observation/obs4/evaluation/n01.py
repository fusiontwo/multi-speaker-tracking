"""E1–5 spatial intervention on a common post hoc diagnostic population."""

import time, json
import numpy as np, soundfile as sf, torch
from models.spatial import *
from inference.arrays import N01, records
from data.scenes import RAW
from models.nemo_score import reference
from training.spatial import Spatial
from pathlib import Path


def targets():
    qc = json.loads((N01 / "qc.json").read_text())
    slots = sorted(qc["slots"], key=lambda r: r["slot"])
    n = qc["capture_frames"]
    path = N01.parents[2] / "programs/Bmr031"
    prog = json.loads((path / "program.json").read_text())
    mask, ref, ids = reference((n + 159) // 160, False)
    y = np.zeros((len(mask), 9), bool)
    y[mask] = ref
    centers = np.arange(0, n - 3839, 3840)
    win = y[: len(centers) * 24].reshape(-1, 24, 9)
    stable = (win.all(1) == win.any(1)).all(1)
    both = stable & (win[:, 0].sum(1) == 2)
    pos = centers[both]
    power = np.zeros((len(pos), 9))
    for i, s in enumerate(slots):
        p = next(r for r in prog["participants"] if r["id"] == s["participant"])
        m0, m1 = p["markers_s"]
        rate = (s["end"]["frame"] - s["start"]["frame"]) / (m1 - m0)
        with sf.SoundFile(path / (p["id"] + ".flac")) as f:
            bounds = np.rint(
                ((pos[:, None] + [0, 3840] - s["start"]["frame"]) / rate + m0)
                * f.samplerate
            ).astype(int)
            for j, (a, b) in enumerate(bounds):
                if win[both, 0, i][j]:
                    f.seek(a)
                    power[j, i] = (f.read(b - a) ** 2).mean()
    sel = (power > 0).sum(1) == 2
    d, w = np.argsort(-power[sel], axis=1)[:, :2].T
    power = power[sel]
    gap = 10 * np.log10(power.max(1) / power[np.arange(len(w)), w])
    return pos[sel], d, w, gap, slots


def load(pos):
    from scipy.io import wavfile

    return np.stack(
        [
            wavfile.read(f, mmap=True)[1][pos[:, None] + np.arange(3840)]
            for f in records("n01")[0]["paths"]
        ],
        2,
    ).astype("f") * np.float32(2**-31)


def calibration(slots):
    z = spectrum(
        load(
            np.array([s["start"]["frame"] - 160 for s in slots])[:, None]
            .repeat(3, 1)
            .reshape(-1)
            + np.tile(np.arange(3) * 3840, len(slots))
        )
    )
    z = (
        z.reshape(len(slots), 3, len(F), 15, 16)
        .transpose(2, 0, 1, 3, 4)
        .reshape(len(F), len(slots), -1, 16)
    )
    return np.linalg.eigh(z.transpose(0, 1, 3, 2) @ z.conj())[1][:, :, :, -1].transpose(
        0, 2, 1
    )


def rank(z, h, d=None):
    # Broad-band matching plus Gram-Schmidt residual fit, normalized per TF cell.
    v = directional(z, h, d)
    first = v[:, :, 0].argmax(1) if d is None else d

    def other(x):
        return np.where(np.arange(x.shape[1]) == first[:, None], -np.inf, x).argmax(1)

    return first, other(v[:, :, 0]), other(v[:, :, 4]), v


def run():
    pos, d, w, gap, slots = targets()
    print("population", len(pos), flush=True)
    x = load(pos)
    deg = np.array([s["start"]["az"] for s in slots])
    prior = bank(UMA, 0.30, deg)
    cal = calibration(slots)
    out = {}
    measurements = {}

    def push(name, first, second):
        p = np.stack([first, second], 1)
        out[name] = p
        ok = (p == w[:, None]).any(1)
        dom = (p == d[:, None]).any(1)
        measurements[name] = dict(
            n=len(d),
            weak=ok.mean(),
            dominant=dom.mean(),
            both=(ok & dom).mean(),
            multi_f1=(ok.sum() + dom.sum()) / (2 * len(d)),
        )

    for k in [2, 4, 8, 16]:
        for strategy in (
            ["fixed", "random", "energy", "adaptive"] if k < 16 else ["fixed"]
        ):
            name = f"{strategy}{k}"
            start = time.perf_counter()
            idx = select(x, k, strategy)
            z = spectrum(np.take_along_axis(x, idx[:, None], axis=2))

            def sub(h):
                return h.transpose(1, 0, 2)[idx].transpose(0, 2, 1, 3)

            a, b, c, v = rank(z, sub(prior))
            push(name + "_raw", a, b)
            push(name + "_null", a, c)
            measurements[name + "_null"]["diagnostic_ms"] = (
                (time.perf_counter() - start) * 1000 / len(x)
            )
            # independent pattern retention via true seat pair and measured sweep vectors
            h = sub(cal)
            ha = h[np.arange(len(x)), :, :, d]
            hb = h[np.arange(len(x)), :, :, w]
            eta = 1 - abs((ha * hb.conj()).sum(2)) ** 2 / np.maximum(
                1e-12, (abs(ha) ** 2).sum(2) * (abs(hb) ** 2).sum(2)
            )
            measurements[name + "_null"]["sweep_eta"] = float(eta.mean())
            out[name + "_idx"] = idx
            if k == 16:
                for label, h in [("direction", prior), ("calibrated", cal)]:
                    a, b, c, v = rank(z, sub(h), d)
                    push("ORACLE_" + label, a, c)
                a, b, c, v = rank(z, sub(cal))
                push("estimated_calibrated", a, c)
    # empirical upper bound on same 4ch candidate family with no oracle direction at the detector
    coll = []
    for g in groups(16, 4):
        a, b, c, _ = rank(spectrum(x[:, :, g]), prior[:, g])
        coll.append(np.stack([a, c], 1))
    cand = np.stack(coll, 1)
    gain = 2 * (cand == w[:, None, None]).any(2) + (cand == d[:, None, None]).any(2)
    pick = cand[np.arange(len(x)), gain.argmax(1)]
    push("ORACLE_best4", *pick.T)
    # label-free 36-bin direction predictions, diagnostic forced two unique seats
    f = np.load(RAW / "array_N01.npz")["adaptive"][pos // 3840]
    for name in ["residual", "raw"]:
        model = Spatial(name == "raw")
        model.load_state_dict(
            torch.load(
                "checkpoints/" + name + ".pt", map_location="cpu", weights_only=True
            )
        )
        with torch.no_grad():
            scores = model(torch.from_numpy(f).float())[0].numpy()
        pair = np.argsort(-scores[:, (np.rint(deg / 10).astype(int) % 36)], axis=1)[
            :, :2
        ]
        push("learned_" + name, *pair.T)
    np.savez(RAW / "N01_spatial.npz", pos=pos, d=d, w=w, gap=gap, deg=deg, **out)
    Path("results/aggregated/N01_spatial.json").write_text(
        json.dumps(measurements, indent=2)
    )
    print(measurements)


if __name__ == "__main__":
    run()
