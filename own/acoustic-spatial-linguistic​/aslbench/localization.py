"""Geometry-based SRP-PHAT, independent of localization reference annotations."""
import itertools
import numpy as np


def circular_error(a, b):
    return abs((np.asarray(a)-np.asarray(b)+180) % 360-180)


def track_angles(angles, alpha=.6):
    state = None
    output = []
    for angle in angles:
        z = np.exp(1j*np.deg2rad(angle))
        state = z if state is None else alpha*z+(1-alpha)*state
        state /= max(abs(state), 1e-12)
        output.append(float(np.rad2deg(np.angle(state)) % 360))
    return np.array(output)


def srp_phat(x, positions, sample_rate=16000, frame_seconds=.1, azimuth_step=2,
             elevation_step=15, sound_speed=343., chunk=8):
    """100-ms center times, 64-ms Hann windows, quarter-sample GCC lookup."""
    x = np.asarray(x, np.float32)
    positions = np.asarray(positions, np.float64)
    nfft, interp = 1024, 4
    nframes = int(len(x)/sample_rate/frame_seconds)
    centers = (np.arange(nframes)+.5)*frame_seconds
    az = np.arange(0, 360, azimuth_step)
    el = np.arange(-90, 91, elevation_step) if np.ptp(positions[:, 2])>.001 else np.array([0])
    aa, ee = np.meshgrid(az, el, indexing='ij')
    grid_az, grid_el = aa.ravel(), ee.ravel()
    a, e = np.deg2rad(grid_az), np.deg2rad(grid_el)
    unit = np.stack([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)], axis=1)
    pairs = np.array(list(itertools.combinations(range(x.shape[1]), 2)))
    # FFT cross Xi*conj(Xj) has its GCC peak at arrival_i-arrival_j.
    lag = -(positions[pairs[:, 0]]-positions[pairs[:, 1]])@unit.T*sample_rate/sound_speed*interp
    low = np.floor(lag).astype(int)
    frac = lag-low
    lo = low % (nfft*interp)
    hi = (low+1) % (nfft*interp)
    bins = np.fft.rfftfreq(nfft, 1/sample_rate)
    band = (bins>=200) & (bins<=3500)
    window = np.hanning(nfft).astype(np.float32)
    predicted_az, predicted_el, prominence = [], [], []
    for begin in range(0, nframes, chunk):
        frames = []
        for center in centers[begin:begin+chunk]:
            left = round(center*sample_rate)-nfft//2
            frame = np.zeros((nfft, x.shape[1]), np.float32)
            start, stop = max(0, left), min(len(x), left+nfft)
            frame[start-left:stop-left] = x[start:stop]
            frames.append(frame*window[:, None])
        spectrum = np.fft.rfft(np.stack(frames), axis=1)
        cross = spectrum[:, :, pairs[:, 0]]*spectrum[:, :, pairs[:, 1]].conj()
        cross = cross/np.maximum(abs(cross), 1e-12)*band[None, :, None]
        gcc = np.fft.irfft(cross.transpose(0, 2, 1), n=nfft*interp, axis=-1)
        pindex = np.arange(len(pairs))[:, None]
        response = ((1-frac)*gcc[:, pindex, lo]+frac*gcc[:, pindex, hi]).mean(axis=1)
        best = np.argmax(response, axis=1)
        predicted_az.extend(grid_az[best])
        predicted_el.extend(grid_el[best])
        prominence.extend(np.max(response, axis=1)-np.median(response, axis=1))
    return dict(times=centers, azimuth=np.asarray(predicted_az), elevation=np.asarray(predicted_el), prominence=np.asarray(prominence))
