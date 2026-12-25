"""Byte and label checks kept separate from inference."""

import json
import wave
import numpy as np
from scipy.io import wavfile
from .data import RUN, ROOT, A, OUT, read, sha, save, arrays


def main():
    checked = []
    for entry in read(A / "sessions.csv"):
        s, c = entry["session"], entry["dataset"]
        m = RUN / s / "run.json"
        if not m.is_file() and c == "wolf":
            continue
        meta = json.loads(m.read_text())
        path = ROOT / "data" / c
        audio = path / matching(meta["input"])
        if not audio.exists():
            continue
        assert sha(audio) == entry["input_sha256"]
        with wave.open(str(audio)) as w:
            assert w.getnframes() // 3840 == meta["chunks"]
        status = "released hash"
        if c in arrays.SAMPLES:
            pcm, labels, paths = arrays.source(c, s)
            assert np.array_equal(wavfile.read(audio, mmap=True)[1], pcm)
            released = "".join(
                f"SPEAKER {s} 1 {a:.7f} {b - a:.7f} <NA> <NA> {id} <NA> <NA>\n"
                for a, b, id in sorted(labels)
                if b > a
            )
            assert (path / (s + ".rttm")).read_text() == released
            status = "identical PCM and RTTM from loader"
        if c == "wolf":
            info = json.loads((path / (s + "_info.json")).read_text())
            for src in info["source_channels_in_order"]:
                f = ROOT.parents[1] / "wolf-dataset" / s / "audio" / src["file"]
                if not f.exists():
                    break
                assert sha(f) == src["sha256"]
            else:
                status = "8 source channel hashes and prepared hash"
        checked.append(
            dict(
                session=s,
                result=status,
                frames=w.getnframes(),
                sample_rate=w.getframerate(),
                tail=w.getnframes() % 3840,
            )
        )
    save("input_verification", checked, OUT)


def matching(p):
    return p.split("/")[-1]


if __name__ == "__main__":
    main()
