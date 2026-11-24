"""Synthesize the time-domain waveforms used by MCA-DCF-DS evaluation and training."""

import numpy as np


def waveform(spectrum):
    """Overlap-add a one-sided 1024-point STFT with the registered 256-sample hop."""
    window = np.hanning(1025)[:-1]
    frames = np.fft.irfft(spectrum, n=1024, axis=0)
    n = 256 * (frames.shape[1] - 1) + 1024
    output = np.zeros(n)
    weight = np.zeros(n)
    for index in range(frames.shape[1]):
        part = slice(index * 256, index * 256 + 1024)
        output[part] += window * frames[:, index]
        weight[part] += window**2
    return output[1024:-1024] / weight[1024:-1024]
