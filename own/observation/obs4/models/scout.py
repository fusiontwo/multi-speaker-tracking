"""Candidate statistics from 4 x 256 samples, no full-resolution unselected branches."""

from models.spatial import groups, F
from scipy.fft import rfft
import numpy as np


def scout(x):
    n = x.shape[-1]
    g = groups(n, 4)[:2]
    u = x.reshape(len(x), 15, 256, n)[:, [1, 6, 9, 13]]
    z = rfft(u * np.hanning(256).astype("f")[None, None, :, None], axis=2)[:, :, F[::3]]
    energy = (abs(z) ** 2).sum(1)
    z = z / np.sqrt(energy[:, None] + 1e-13)
    p = (z[:, :, :, g] * z[:, :, :, np.roll(g, 1, axis=1)].conj()).sum(1)
    rho = (abs(p) ** 2).clip(0, 1)
    e = np.log(energy[:, :, g] + 1e-12)
    return np.stack(
        [
            a.mean((1, 3))
            for a in (
                e,
                e**2,
                rho,
                rho * (1 - rho),
                p.real,
                abs(p.imag),
                rho[:, :3],
                rho[:, 3:],
                e[:, :3] - e[:, -3:],
            )
        ],
        2,
    )
