"""Compare observed microphone delays with the RSL diagram using development noise recordings."""
from itertools import combinations
import numpy as np


def compare_delays(pcm, rate, coordinates, distance_cm, angle):
    raw = pcm[:, 1:5] if pcm.shape[1] == 6 else pcm
    assert raw.shape[1] == 4
    length = 2048
    signals = raw[:10*rate]
    frames = signals[:len(signals)//length*length].reshape(-1, length, 4)
    spectra = np.fft.rfft(frames*np.hanning(length)[None,:,None], axis=1)
    freqs = np.fft.rfftfreq(length, 1/rate)
    band = (freqs >= 300) & (freqs <= 4000)
    theta = np.deg2rad(angle)
    source = distance_cm/100*np.array([np.cos(theta), np.sin(theta), 0.])
    travel = np.linalg.norm(source[None,:]-coordinates, axis=1)
    pairs = []
    for i,j in combinations(range(4), 2):
        cross = (spectra[:,:,i]*spectra[:,:,j].conj()).mean(axis=0)
        cross = np.where(band, cross/np.maximum(np.abs(cross), 1e-12), 0)
        gcc = np.fft.irfft(cross, n=length)
        bound = int(np.ceil(rate*np.linalg.norm(coordinates[i]-coordinates[j])/343.))
        lags = np.arange(-bound, bound+1)
        observed = int(lags[np.argmax(gcc[lags % length])])
        theoretical = float((travel[i]-travel[j])*rate/343.)
        pairs.append(dict(mics=[i+1,j+1], measured_delay_samples=observed,
                          geometry_delay_samples=theoretical))
    return dict(angle_deg=angle, distance_cm=distance_cm, source_samples=len(signals),
                sample_rate=rate, fft_size=length, frequency_band_Hz=[300,4000], pairs=pairs)
