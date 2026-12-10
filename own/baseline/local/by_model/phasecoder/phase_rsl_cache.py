"""Stream the official archive once for Small development inference and the GI native-hop mask."""

import argparse
import hashlib
import fcntl
import io
import json
from math import gcd
from pathlib import Path
import sys
import tarfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_replay as replay  # noqa: E402

sys.path.insert(0, str(replay.BASE / "local/tools"))
from verify_audio_archive import OrderedRanges, SOURCES  # noqa: E402


def hop_counts(mic, rate, length, n):
    if str(replay.evaluation.VAD_DIR) not in sys.path:
        sys.path.insert(0, str(replay.evaluation.VAD_DIR))
    import webrtcvad

    v = webrtcvad.Vad(0)
    w = rate // 100
    bits = np.array(
        [
            v.is_speech(x.tobytes(), rate)
            for x in np.ascontiguousarray(mic[: len(mic) // w * w]).reshape(-1, w)
        ],
        dtype=np.uint8,
    )
    blocks = np.pad(bits, (0, max(0, n * 25 - len(bits))))[: n * 25].reshape(n, 25).sum(1)
    samples = np.zeros(length + (-length) % 128, dtype=np.uint8)
    expanded = np.repeat(bits, 160)
    m = min(length, len(expanded))
    samples[:m] = expanded[:m]
    starts = np.arange(0, len(samples) - 511, 128)
    c = np.r_[0, np.cumsum(samples, dtype=np.int32)]
    active = c[starts + 512] - c[starts] >= 342
    frames = (starts + 255) // 4000
    use = active & (frames < n)
    return blocks, np.bincount(frames[use], minlength=n).astype(np.uint8)


def prepare(cache, archive=None):
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (cache / "complete.json").unlink(missing_ok=True)
        build_cache(cache, archive)


def build_cache(cache, archive):
    index = replay.ARCHIVE / "rsl"
    rows = {}
    arrays = {}
    counts = {}
    native = {}
    for split in ("dev", "test"):
        manifest = json.loads((index / f"rsl-{split}.json").read_bytes())["recordings"]
        off = 0
        with np.load(index / f"rsl-{split}.npz") as z:
            counts[split] = z["webrtc_counts"][:, 0]
        for row in manifest:
            n = row["frames"]
            rows[row["member"]] = (split, off, row)
            off += n
        native[split] = np.zeros(off, dtype=np.uint8)
        if split == "dev":
            arrays[split] = np.lib.format.open_memmap(
                cache / "dev.npy", "w+", np.float32, (off, 4000, 4)
            )
    url, size, md5 = SOURCES["rsl2019"]
    if archive:
        assert archive.stat().st_size == size
        with archive.open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == replay.evaluation.RSL_SHA
    stream = archive.open("rb") if archive else OrderedRanges(url, size)
    seen = set()
    with stream, tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            if member.name not in rows:
                continue
            assert member.name not in seen
            seen.add(member.name)
            split, off, row = rows[member.name]
            n = row["frames"]
            raw = tar.extractfile(member).read()
            assert hashlib.sha256(raw).hexdigest() == row["raw_sha256"]
            rate, pcm = wavfile.read(io.BytesIO(raw))
            idx = [0, 1, 2, 3] if pcm.shape[1] == 4 else [1, 2, 3, 4]
            g = gcd(rate, 16000)
            wave = resample_poly(pcm[:, idx].astype(np.float32) / 32768, 16000 // g, rate // g, axis=0)
            assert len(wave) // 4000 == n
            blocks, native[split][off : off + n] = hop_counts(pcm[:, idx[0]], rate, len(wave), n)
            np.testing.assert_array_equal(blocks, counts[split][off : off + n])
            if split == "dev":
                arrays[split][off : off + n] = wave[: n * 4000].reshape(n, 4000, 4)
            if len(seen) % 1000 == 0:
                print(len(seen), flush=True)
        if not archive:
            while stream.read(1 << 20):
                pass
            assert stream.sha.hexdigest() == replay.evaluation.RSL_SHA and stream.md5.hexdigest() == md5
    assert seen == rows.keys()
    arrays["dev"].flush()
    np.savez_compressed(cache / "native-hops.npz", **native)
    (cache / "complete.pending").write_text(
        json.dumps(
            dict(
                recordings=len(seen),
                archive_sha256=replay.evaluation.RSL_SHA,
                frames={k: len(v) for k, v in native.items()},
            )
        )
    )

    (cache / "complete.pending").replace(cache / "complete.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    prepare(a.cache, a.archive)
