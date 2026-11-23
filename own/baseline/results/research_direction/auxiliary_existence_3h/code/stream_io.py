"""Raw waveform handling and the previously frozen directional query operator."""

import numpy as np
import soundfile as sf
import webrtcvad
from auxlib import FS
from signals import scan


def slice_audio(path, start, length, channels=None):
    with sf.SoundFile(path) as f:
        assert f.samplerate == FS
        lo = max(start, 0)
        hi = min(start + length, len(f))
        shape = (length, f.channels)
        audio = np.zeros(shape, "float32")
        if hi > lo:
            f.seek(lo)
            audio[lo - start : hi - start] = f.read(hi - lo, dtype="float32", always_2d=True)
    return audio if channels is None else audio[:, channels]


def raw_block(row, b):
    if len(row["raw"]) == 1:
        return slice_audio(row["raw"][0], b * FS, FS)
    return np.column_stack([slice_audio(p, b * FS, FS)[:, 0] for p in row["raw"]])


def beam_pair(x):
    a = np.rint(x[:, [0, 1, 3, 5]] * 32768).astype("int16")
    r, y = scan(a, webrtcvad.Vad(2), webrtcvad.Vad(2))
    return np.column_stack([x[:, 0], y.astype("float32") / 32768]), r["env"]
