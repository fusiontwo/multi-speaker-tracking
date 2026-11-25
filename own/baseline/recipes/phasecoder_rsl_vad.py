"""Compute the RSL WebRTC speech masks without choosing a mode by benchmark score."""
from pathlib import Path
import sys

import numpy as np

root = (Path(__file__).resolve().parents[1] / ".artifacts").resolve()
sys.path.insert(0, str(root / "tools/rsl-vad"))
import webrtcvad


def masks(pcm, sample_rate, windows):
    # WebRTC accepts 10 ms int16 frames at the native rate. Sample the frame
    # containing the center of each non-overlapping PhaseCoder 250 ms window.
    if pcm.dtype != np.int16 or sample_rate not in (8000, 16000, 32000, 48000):
        raise ValueError((pcm.dtype, sample_rate))
    width = sample_rate // 100
    channel = np.ascontiguousarray(pcm[:, 0])
    frames = channel[:len(channel) // width * width].reshape(-1, width)
    centers = np.arange(windows) * 25 + 12
    result = []
    for mode in range(4):
        vad = webrtcvad.Vad(mode)
        labels = [vad.is_speech(frame.tobytes(), sample_rate) for frame in frames]
        result.append(np.asarray(labels, dtype=bool)[centers])
    return np.stack(result)
