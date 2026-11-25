from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from common.file_hash import sha256_file

digest = sha256_file


def iter_jsonl(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path):
    return list(iter_jsonl(path))


def write_jsonl(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def load_audio(recording, start=0, end=None, channels=None):
    """Read identical integer sample ranges, returning [sample, channel]. Never align/normalize.

    Multichannel files preserve interleaving. Multiple mono files are accepted only
    with a manifest synchronization authority and identical lengths/rates.
    No padding, truncation, resampling, inferred geometry, or channel duplication.
    """
    paths = recording["audio_paths"]
    info = [sf.info(p) for p in paths]
    if len(paths) > 1:
        if not recording.get("synchronization_evidence"):
            raise ValueError("Unverified multi-file synchronization")
        if any(i.channels != 1 for i in info):
            raise ValueError("Multi-file input must consist of mono channels")
    if len({(i.samplerate, i.frames) for i in info}) != 1:
        raise ValueError("Sample rates or lengths differ")
    sr = info[0].samplerate
    first_sample = round(start * sr)
    stop_sample = info[0].frames if end is None else round(end * sr)
    if not 0 <= first_sample < stop_sample <= info[0].frames:
        raise ValueError("Invalid audio interval")
    tracks = [
        sf.read(p, start=first_sample, stop=stop_sample, dtype="float32", always_2d=True)[0]
        for p in paths
    ]
    out = tracks[0] if len(tracks) == 1 else np.concatenate(tracks, axis=1)
    if channels is not None:
        if (
            not channels
            or len(channels) != len(set(channels))
            or any(c < 0 or c >= out.shape[1] for c in channels)
        ):
            raise ValueError("Invalid or duplicate channel index")
        out = out[:, channels]
    return out, sr


def read_rttm_recording(path, sid):
    """Read one complete recording and reject RTTM from a different session."""
    spans = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        _, recording, _, onset, duration, _, _, speaker, *_ = line.split()
        if recording != sid:
            raise ValueError(
                f"Unexpected recording {recording} in {path}, expected {sid}"
            )
        start = float(onset)
        spans.append(
            {"speaker": speaker, "start": start, "end": start + float(duration)}
        )
    return spans
