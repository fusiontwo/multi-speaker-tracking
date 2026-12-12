"""Compare every WAV member of the RSL2019 release to the scored recording manifests."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from math import gcd
import tarfile
import wave

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[3]
SCORES = ROOT / "audit/protocol-recovery-20261211"


def inventory(archive, output):
    known = {}
    for split in ("dev", "test"):
        with np.load(SCORES / f"rsl-{split}-scoring.npz") as z:
            for name, sha, count in zip(
                z["recording_names"],
                z["wav_sha256"],
                z["recording_frames"],
                strict=True,
            ):
                key = name.decode()
                if key in known:
                    raise ValueError(f"Duplicate scored path {key}")
                known[key] = split, sha.decode(), int(count)
    counts = Counter()
    names = set()
    hashes = Counter()
    mismatches = []
    rows = []
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.lower().endswith(".wav"):
                continue
            name = member.name
            data = tar.extractfile(member).read()
            sha = hashlib.sha256(data).hexdigest()
            with wave.open(io.BytesIO(data)) as wav:
                channels, rate, samples = (
                    wav.getnchannels(),
                    wav.getframerate(),
                    wav.getnframes(),
                )
                width = wav.getsampwidth()
                payload = wav.readframes(samples)
                if len(payload) != samples * channels * width:
                    raise ValueError(f"Truncated WAV {name}")
            group, expected, windows = known.get(
                name, (Path(name).stem.split("_")[-1], None, None)
            )
            converted = ""
            if name in names:
                raise ValueError(f"Duplicate TAR member {name}")
            if expected:
                if channels not in (4, 6) or width != 2:
                    raise ValueError(f"Cannot select the four microphones from {name}")
                pcm = np.frombuffer(payload, dtype="<i2").reshape(-1, channels)
                indices = [0, 1, 2, 3] if channels == 4 else [1, 2, 3, 4]
                factor = gcd(16000, rate)
                w = resample_poly(
                    pcm[:, indices].astype("f4") / 32768,
                    16000 // factor,
                    rate // factor,
                    axis=0,
                )
                converted = hashlib.sha256(
                    w.astype("<f4", copy=False).tobytes()
                ).hexdigest()
                if expected != sha or windows != len(w) // 4000:
                    mismatches.append(name)
            elif group not in ("TSP", "NOISE"):
                group = "unscored_recording"
            names.add(name)
            hashes[sha] += 1
            counts[group] += 1
            rows.append(
                (name, group, sha, rate, channels, width, samples, windows, converted)
            )
    speech_grid = {
        f"RSL2019/{d}cm/RSL_{d}_{a}/RSL_{d}_{a}_{s}{i:03}_{u}.wav"
        for d in (100, 150)
        for a in range(0, 360, 5)
        for s in "FM"
        for i in range(1, 4)
        for u in range(1, 31)
    }
    output.mkdir(parents=True, exist_ok=True)
    with (
        (output / "rsl-release.csv.gz").open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz,
        io.TextIOWrapper(gz, newline="") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            (
                "path",
                "group",
                "wav_sha256",
                "rate_hz",
                "channels",
                "sample_bytes",
                "samples_per_channel",
                "scored_windows",
                "float32_16khz_4mic_sha256",
            )
        )
        writer.writerows(sorted(rows))
    summary = dict(
        wav_members=len(rows),
        groups=dict(counts),
        unique_wav_hashes=len(hashes),
        missing_from_archive=sorted(set(known) - names),
        mismatches=mismatches,
        unscored_speech=sorted(k for k in speech_grid & names if k not in known),
        nominal_speech_grid_missing=sorted(speech_grid - names),
        dev_outside_grid=sorted(
            k for k, v in known.items() if v[0] == "dev" and k not in speech_grid
        ),
        archive_receipt=json.loads((archive.parent / "verified.json").read_text())
        if (archive.parent / "verified.json").is_file()
        else None,
    )
    (output / "rsl-release.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(counts, len(speech_grid - names), len(mismatches))
    if mismatches or set(known) - names:
        raise ValueError("Scored WAV roster differs from release")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    inventory(a.archive, a.output)
