"""Identity-indexed inference on a continuous seven-channel recording.

The DCF-DS reader retains the enrollment order up to capacity and end-anchors
the last window. The cited MVDR acts on each native complex spectrum. A Hann
analysis interior is used for exact coverage on the original sample clock.
"""
import numpy as np
import torch

from baselines.mca_dcf_ds.author_mvdr import beamform
from experiments.notsofar_adapted_separation import invert_interior


def valid_starts(length, width, hop, n_fft):
    interior = width - 2 * n_fft
    if length < 1 or not 0 < hop <= interior:
        raise ValueError('Window, hop and reliable synthesis interval do not cover the recording')
    last = max(length - interior, 0)
    starts = list(range(0, last + 1, hop))
    if starts[-1] != last:
        starts.append(last)
    return starts


def select_roster(posterior, capacity):
    if len(posterior) <= capacity:
        return np.arange(len(posterior))
    return np.argsort(posterior.sum(1), kind='stable')[-capacity:]


def separate(audio, probabilities, model, stft, cfg, observer=None):
    length, channels = audio.shape
    n_fft, step = cfg['stft_frame'], cfg['stft_step']
    width, hop = cfg['window_samples'], cfg['hop_samples']
    capacity = cfg['local_slots']
    speakers = len(probabilities)
    if (channels != 7 or not speakers or probabilities.ndim != 2 or not probabilities.shape[1]
            or abs(probabilities.shape[1] * 160 - length) > 640):
        raise ValueError('Invalid array or NSD time axis')
    total = np.zeros((speakers, length), np.float32)
    counts = np.zeros_like(total, dtype=np.uint16)
    coverage = np.zeros(length, dtype=np.uint16)
    windows = []
    max_error = 0.
    for first in valid_starts(length, width, hop, n_fft):
        start = first - n_fft
        block = np.zeros((width, channels), np.float32)
        lo, hi = max(0, start), min(length, start + width)
        block[lo-start:hi-start] = audio[lo:hi]
        with torch.inference_mode():
            tensor = torch.from_numpy(block.T.copy()).to(cfg['device'])[None]
            z = torch.complex(*stft(tensor, cplx=True))
            centers = start + n_fft // 2 + np.arange(z.shape[-1]) * step
            valid = (centers >= 0) & (centers < length)
            p = np.zeros((speakers, len(centers)), np.float32)
            p[:, valid] = probabilities[:, np.minimum(centers[valid] // 160, probabilities.shape[1]-1)]
            slots = select_roster(p, capacity)
            activity = np.zeros((capacity, len(centers)), np.float32)
            activity[:len(slots)] = p[slots]
            masks = model(z.permute(0, 1, 3, 2), torch.from_numpy(activity).to(cfg['device'])[None])
            x = z[0].cpu().numpy().astype(np.complex128)
            speech = masks['speech_masks'][0].cpu().numpy().astype(float)
            noise = masks['noise_mask'][0, None].cpu().numpy().astype(float)
            separated, _ = beamform(x, speech, noise)
        if observer is not None:
            observer(x, speech, noise, separated)
        restored = invert_interior(np.concatenate([x[:1], separated[:len(slots)]]), n_fft, step)
        stop = min(length, first + restored.shape[1])
        size = stop - first
        err = float(np.max(np.abs(restored[0, :size] - audio[first:stop, 0])))
        if err > 2e-5:
            raise ValueError(f'Raw microphone round trip changed the sample clock ({err:g})')
        max_error = max(max_error, err)
        total[slots, first:stop] += restored[1:, :size]
        counts[slots, first:stop] += 1
        coverage[first:stop] += 1
        windows.append(dict(start_sample=start, valid_start=first, valid_end=stop, slots=slots.tolist()))
    if not coverage.min() or not np.isfinite(total).all():
        raise ValueError('Invalid overlap-mean reconstruction')
    np.divide(total, counts, out=total, where=counts > 0)
    return total, windows, max_error
