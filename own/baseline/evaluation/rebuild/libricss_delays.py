"""Estimate six mic-0-referenced delays using only estimated single-speaker activity."""

import numpy as np


def estimate_delays(mix, active):
    if mix.ndim != 2 or mix.shape[1] != 7 or active.ndim != 2:
        raise ValueError("Expected seven-channel waveform and a speaker-by-frame activity mask")
    fft_size, hop, sample_rate = 4096, 1024, 16000
    starts = np.arange(0, len(mix) - fft_size + 1, hop)
    # GSS activities are centred at frame * 256 + 512. All centres in the
    # analysis window must agree on a single estimated speaker.
    single = active & (active.sum(0) == 1)
    bins = np.arange(fft_size // 2 + 1)
    bins = bins[(bins * sample_rate / fft_size >= 125) & (bins < fft_size // 2)]
    lags = np.arange(-50, 51) / 10
    steering = np.exp(2j * np.pi / fft_size * bins[:, None] * lags)
    window = np.hanning(fft_size)
    delays, support = [], []
    frames = np.lib.stride_tricks.sliding_window_view(mix, fft_size, axis=0)
    for activity in single:
        # Thirteen complete GSS analysis windows lie inside each 4096-sample
        # observation with a complete 1024-sample GSS window.
        activity_windows = np.lib.stride_tricks.sliding_window_view(activity, 13)
        selected = starts[activity_windows[starts // 256].all(axis=-1)]
        if not len(selected):
            raise ValueError("No estimated solo support for a speaker in this recording")
        cross = np.zeros((6, len(bins)), dtype=np.complex128)
        for offset in range(0, len(selected), 64):
            obs = frames[selected[offset:offset + 64]] * window
            spectrum = np.fft.rfft(obs)[..., bins]
            cpsd = spectrum[:, 1:] * spectrum[:, :1].conj()
            cross += (cpsd / np.maximum(np.abs(cpsd), 1e-9)).sum(0)
        delays.append(lags[np.argmax((cross @ steering).real, axis=1)])
        support.append(len(selected))
    return np.stack(delays), support
