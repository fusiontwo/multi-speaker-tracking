"""Offline SRP-PHAT diagnostic, same post-hoc N01 dual blocks and nine known seats."""

from models.spatial import bank, UMA, spectrum
from evaluation.n01 import load, RAW
from evaluation.score import OUT
import numpy as np, json


def main():
    z = np.load(RAW / "N01_spatial.npz")
    h = bank(UMA, 0.30, z["deg"])
    scores = []
    for i in range(0, len(z["pos"]), 24):
        x = spectrum(load(z["pos"][i : i + 24]))
        ph = x / np.maximum(abs(x), 1e-10)
        # Diagonal auto-power is direction-independent. Off-diagonal terms are PHAT pair scores.
        scores.append((abs(ph @ h.conj()) ** 2).mean((1, 2)))
    score = np.concatenate(scores)
    idx = np.argsort(-score, axis=1)[:, :2]
    w, d = [(idx == z[k][:, None]).any(1) for k in ("w", "d")]
    res = dict(
        n=len(w),
        weak=w.mean(),
        dominant=d.mean(),
        both=(w & d).mean(),
        multi_f1=(w.sum() + d.sum()) / (2 * len(w)),
    )
    (OUT / "N01_phat.json").write_text(json.dumps(res, indent=2))
    np.savez(RAW / "N01_phat.npz", pos=z["pos"], idx=idx, score=score)
    print(res)


if __name__ == "__main__":
    main()
