"""Prepare synchronized Idiap WOLF array channels from a local corpus copy."""

import csv
import os
import wave
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.signal import resample_poly

from tools.paths import DATA_DIR, ROOT

SESSIONS = tuple(f"wolf_{i}" for i in range(1, 15))
SOURCE_RATE = 48000
CHANNELS = 8


def seat_directions(meeting):
    """Return unit steering directions in array coordinates for the supplied plan."""
    if meeting != "wolf_4":
        return None
    path = DATA_DIR / "wolf" / "wolf_4_seats.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["seat"] for r in rows] != list("ABCDEFGHIJ"):
        raise ValueError(f"{path}: expected seats A–J in order")
    # Diagram units, with the origin at the array. Only azimuth is known.
    xy = np.array([(float(r["x_right"]), float(r["y_up"])) for r in rows])
    radii = np.linalg.norm(xy, axis=1, keepdims=True)
    if not np.isfinite(radii).all() or (radii == 0).any():
        raise ValueError(f"{path}: invalid seat direction")
    # Array channel 1 is approximately leftward in the plan. The circular
    # mean azimuth offset estimated from wolf_3 was -179 degrees.
    return -xy / radii


def array_positions():
    # Approximation, not surveyed coordinates. In wolf_4 opposing channels
    # show ~27-28 samples of peak delay at 48 kHz, adjacent ones ~10.
    angle = np.arange(CHANNELS) * np.pi / 4
    xyz = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
    return (0.10 * xyz).astype(np.float32)


def convert(files, target):
    """Downsample all channels on the same sample grid without block-edge seams."""
    if len(files) != CHANNELS:
        raise ValueError(f"Expected {CHANNELS} array channels")
    with ExitStack() as stack:
        sources = [stack.enter_context(wave.open(str(p), "rb")) for p in files]
        frames = sources[0].getnframes()
        for path, src in zip(files, sources):
            if src.getparams()[:4] != (1, 2, SOURCE_RATE, frames) or frames == 0:
                raise ValueError(
                    f"{path}: expected equally long mono 48 kHz PCM16 channels"
                )

        out = stack.enter_context(wave.open(str(target), "wb"))
        out.setparams((CHANNELS, 2, SOURCE_RATE // 3, 0, "NONE", "not compressed"))
        # scipy's 1:3 FIR has 30 input samples of support on each side.
        # Keep the overlap and block size divisible by three for phase alignment.
        block, margin = SOURCE_RATE * 5, 60
        for start in range(0, frames, block):
            stop = min(start + block, frames)
            left, right = max(start - margin, 0), min(stop + margin, frames)
            x = np.empty((right - left, CHANNELS), dtype=np.float32)
            for i, src in enumerate(sources):
                src.setpos(left)
                raw = src.readframes(right - left)
                if len(raw) != 2 * (right - left):
                    raise EOFError(f"Truncated WAV: {files[i]}")
                x[:, i] = np.frombuffer(raw, dtype="<i2")
            y = resample_poly(x, 1, 3, axis=0)
            offset = (start - left) // 3
            y = y[offset : offset + (stop - start + 2) // 3]
            out.writeframesraw(np.rint(y).clip(-32768, 32767).astype("<i2").tobytes())


def prepare(meeting):
    if meeting not in SESSIONS:
        raise ValueError(f"Unknown WOLF recording: {meeting}")
    directory = DATA_DIR / "wolf"
    target = directory / f"{meeting}_array.wav"
    if target.is_file():
        return target

    root = Path(os.environ.get("WOLF_ROOT", ROOT.parents[1] / "wolf-dataset"))
    audio = root / meeting / "audio"
    files = [audio / f"{meeting}_array{i}.wav" for i in range(1, CHANNELS + 1)]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Set WOLF_ROOT to the extracted Idiap WOLF directory "
                "(https://zenodo.org/records/4633635)."
            )
    print(f"Converting {audio} array1–8, 48 kHz → 16 kHz: {target}", flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, suffix=".wav.part", delete=False) as f:
        tmp = Path(f.name)
    try:
        convert(files, tmp)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target
