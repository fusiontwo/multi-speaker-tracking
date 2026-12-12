"""Measure dry-speech activity at the exact 250 ms crops consumed by noisy training."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_room_continue import R

sys.path.insert(0, str(R.ART / "tools/rsl-vad"))
import webrtcvad


def run(folder):
    by_voice = defaultdict(Counter)
    dropped = 0
    for path in folder.glob("draws-*.npz"):
        with np.load(path) as data:
            names = data["utterances"]
            rows = data["draws"].reshape(-1, data["draws"].shape[-1])
            dropped += int(rows[:, 5].sum())
            for (i, offset), n in zip(
                *np.unique(
                    rows[rows[:, 5] == 0, 2:4].astype(int), axis=0, return_counts=True
                )
            ):
                by_voice[str(names[i])][int(offset)] += int(n)
    paths = {p.stem: p for p in R.libri_files("train-clean-100")}
    counts = np.zeros(26, dtype="i8")
    for name, positions in by_voice.items():
        pcm, rate = sf.read(paths[name], dtype="int16")
        assert rate == 16000 and pcm.ndim == 1
        for remainder in {start % 160 for start in positions}:
            vad = webrtcvad.Vad(0)
            window = pcm[remainder:][: ((len(pcm) - remainder) // 160) * 160].reshape(
                -1, 160
            )
            bit = np.array(
                [vad.is_speech(chunk.tobytes(), rate) for chunk in window], dtype=int
            )
            total = np.r_[0, np.cumsum(bit)]
            for start, n in positions.items():
                if start % 160 == remainder:
                    first = start // 160
                    counts[total[first + 25] - total[first]] += n
    return dict(
        source_kept=int(counts.sum()),
        dropped=dropped,
        below_17=int(counts[:17].sum()),
        empty_250ms=int(counts[0]),
        active_10ms_packets_histogram=counts.tolist(),
        mode=0,
        frame_ms=10,
        signal="original dry LibriSpeech with VAD history, before room propagation",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.folder), indent=2) + "\n")
