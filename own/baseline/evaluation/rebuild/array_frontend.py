"""Create time-aligned multichannel controls from preceding audio for the same diarizer."""

import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--roster", type=Path, help="Use official NOTSOFAR test meetings instead of dev"
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    for key in ("mean", "steered"):
        (a.out / key).mkdir()
    rows = [json.loads(l) for l in a.manifest.open()]
    roster = (
        {d["session"] for d in json.loads(a.roster.read_text())} if a.roster else None
    )
    split = "test" if roster is not None else "dev"
    selected = [
        r
        for r in rows
        if r["dataset"] == "notsofar"
        and r["split"] == split
        and (roster is None or r["session"] in roster)
    ]
    if roster is not None and (
        {r["session"] for r in selected} != roster or len(roster) != 80
    ):
        raise ValueError("Incomplete official test roster")
    for r in sorted(selected, key=lambda r: r["session"]):
        rec = next(x for x in r["recordings"] if x["recording"] == "mc_plaza_0")
        sig = []
        for file in rec["audio_paths"]:
            x, sr = sf.read(file, dtype="float32")
            assert sr == 16000 and x.ndim == 1
            sig.append(x)
        audio = np.stack(sig, axis=1)
        n, m = audio.shape
        assert m == 7
        simple = audio.mean(1)
        beam = np.empty(n, dtype="float32")
        shifts = np.zeros(m, dtype=int)
        lags = np.arange(-8, 9)
        for i in range(0, n, 5 * sr):
            stop = min(i + 5 * sr, n)
            clip = audio[i:stop]
            # Estimate five-second block delays from the preceding second. Initial block uses zero delay.
            if i:
                spec = np.fft.rfft(audio[i - sr : i], axis=0)
                cross = spec * spec[:, :1].conj()
                corr = np.fft.irfft(cross / np.maximum(abs(cross), 1e-10), n=sr, axis=0)
                shifts = lags[np.argmax(corr[lags], axis=0)]
            aligned = np.zeros_like(clip)
            for c, shift in enumerate(shifts):
                lo = max(0, i + shift)
                hi = min(n, stop + shift)
                if hi > lo:
                    aligned[lo - i - shift : hi - i - shift, c] = audio[lo:hi, c]
            beam[i:stop] = aligned.mean(1)
        for label, v in [("mean", simple), ("steered", beam)]:
            sf.write(a.out / label / (r["session"] + ".wav"), v, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
