"""Waveform-only extraction from native UMA, no annotation loading."""

import os, json, subprocess, hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
from inference.physical import pcm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT.parents[2] / "uma16-data-gen/data"
EP = BASE / "N08_2026-12-09/episodes/A1"


def probe(p):
    (stream,) = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=channels,sample_rate,duration_ts,bits_per_raw_sample",
                "-of",
                "json",
                str(p),
            ]
        )
    )["streams"]
    assert [
        int(stream[k]) for k in ["sample_rate", "channels", "bits_per_raw_sample"]
    ] == [16000, 16, 32]
    return stream["duration_ts"]


def inputs():
    files = sorted(EP.glob("uma16-*.wv"))
    assert [f.name for f in files] == [f"uma16-{i:02}.wv" for i in range(1, 11)]
    lengths = [probe(p) for p in files]
    assert lengths[:-1] == [4800000] * 9 and lengths[-1] == 424000
    n = sum(lengths)
    return dict(id="N08_A1", paths=[str(f) for f in files], samples=n, frames=n)


def main():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    row = inputs()
    out = HERE / "mic0.wav"
    tmp = HERE / "mic0.partial.wav"
    n = row["samples"]
    count = 0
    h = hashlib.sha256()
    sq = np.zeros(16)
    if not out.exists():
        with sf.SoundFile(tmp, "w", 16000, 1, subtype="FLOAT") as f:
            for data in pcm(row):
                z = data.reshape(-1, 16)[: n - count]
                assert np.isfinite(z).all()
                sq += np.einsum("ij,ij->j", z, z, dtype=np.float64)
                ch = z[:, 0].copy()
                h.update(ch.tobytes())
                f.write(ch)
                count += len(z)
        assert n == count and (sq > 0).all()
        h2 = hashlib.sha256()
        for b in sf.blocks(tmp, blocksize=65536, dtype="float32"):
            h2.update(b.tobytes())
        assert h.digest() == h2.digest()
        print("RMS", (sq / n) ** 0.5, "ch0 raw sha", h.hexdigest())
        tmp.replace(out)
    info = sf.info(out)
    assert (info.frames, info.channels, info.samplerate, info.subtype) == (
        n,
        1,
        16000,
        "FLOAT",
    )
    print(out, n)


if __name__ == "__main__":
    main()
