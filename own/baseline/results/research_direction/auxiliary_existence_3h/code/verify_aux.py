"""Deploy the fixed, lightweight existence verifier on the actual output waveforms and synchronized microphones."""

import argparse
from tempfile import TemporaryDirectory
from time import perf_counter
import pandas as pd
import soundfile as sf
from scipy.special import expit
import numpy as np
import json
from auxlib import FS, OUT, TMP, read
from blind_features import A, S, acoustic, spatial, Embeddings

FEATURE_SETS = {"Acoustic-only": A, "Spatial-only": S, "Acoustic + Spatial": A + S}


def score_table(table, weights, mode):
    rule = weights["models"][mode]
    x = table[rule["columns"]].to_numpy(dtype="float64")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite input")
    x = np.clip(x, rule["low"], rule["high"])
    parts = (x - np.array(rule["mean"])) / np.array(rule["scale"]) * np.array(rule["coef"])
    return expit(parts.sum(1) + rule["bias"]), parts


def predict(x, y, weights):
    if x.shape != (FS, 7) or y.shape != (FS, 2) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(
            "Expected 1 s, 16 kHz, seven synchronized microphone channels and two finite output streams."
        )
    TMP.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    with TemporaryDirectory(dir=TMP) as root:
        embed = Embeddings(root).batch([y])[0]
    row = acoustic(y) | spatial(x, y) | embed
    t = pd.DataFrame([row])
    out = {"No Verification": dict(score=1.0, decision="ACCEPT")}
    for m in FEATURE_SETS:
        v, parts = score_table(t, weights, m)
        out[m] = dict(
            score=float(v[0]),
            decision="ACCEPT" if v[0] >= weights["models"][m]["threshold"] else "REJECT",
        )
    return dict(policies=out, total_cold_ms=1000 * (perf_counter() - start))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--array",
        nargs="+",
        required=True,
        help="one interleaved seven-channel WAV or seven mono WAVs in mic order",
    )
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--primary")
    p.add_argument("--auxiliary")
    p.add_argument(
        "--directional",
        action="store_true",
        help="reconstruct the earlier directional candidate directly from raw microphones",
    )
    p.add_argument(
        "--output-block", type=int, help="start second in precomputed output WAVs, defaults to --block"
    )
    a = p.parse_args()

    def load(path, b):
        v, rate = sf.read(path, start=b * FS, frames=FS, dtype="float32", always_2d=True)
        if rate != FS or len(v) != FS:
            raise ValueError("Incomplete 16 kHz block")
        return v

    x = np.column_stack([load(f, a.block) for f in a.array])
    if a.directional:
        if a.primary or a.auxiliary:
            p.error("Choose directional reconstruction or both estimated output files.")
        from stream_io import beam_pair

        y = beam_pair(x)[0]
    else:
        if not a.primary or not a.auxiliary:
            p.error("Supply both separated output files.")
        b = a.block if a.output_block is None else a.output_block
        y = np.column_stack([load(f, b) for f in [a.primary, a.auxiliary]])
    print(json.dumps(predict(x, y, read(OUT / "verifier.json")), indent=2))


if __name__ == "__main__":
    main()
