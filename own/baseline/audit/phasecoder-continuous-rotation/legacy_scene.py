"""Frozen CPU reference from gate3d, pre-edit file SHA256 0bb16f38ccaa2537e6abd3b4efe412c11e7c5bda0c3e0d7e1767fd55e861ed30."""
import numpy as np


def generator(R, C, grids):
    az_g, el_g, di_g = grids
    def ctx_of(u, rng):
        o = int(rng.integers(0, len(u) - R.FRAME + 1))
        x = np.zeros(R.CTX, np.float32)
        seg = u[max(0, o - R.LH + 1):o + R.FRAME].astype(np.float32) / 32768.0
        x[R.CTX - len(seg):] = seg
        return x

    def scene(rng, n, utts, bank=None, geometry_rng=None):
        if bank is None:
            diam = rng.uniform(0.07, 0.18, n)
            u = rng.normal(size=(n, C, 3))
            u /= np.linalg.norm(u, axis=2, keepdims=True)
            mics = u * (diam[:, None, None] / 2) * rng.uniform(0, 1, (n, C, 1)) ** (1 / 3)
            mics -= mics.mean(axis=1, keepdims=True)
        else:                                             # K fixed geometries (diversity diagnostic)
            picker = rng if geometry_rng is None else geometry_rng
            mics = bank[picker.integers(len(bank), size=n)]
        az = rng.uniform(-180, 180, n)
        d = rng.uniform(1.0, 3.0, n)
        src = np.stack([d * np.cos(np.radians(az)), d * np.sin(np.radians(az)), np.zeros(n)], 1)
        dist = np.linalg.norm(src[:, None, :] - mics, axis=2)                  # (n, C)
        spc = np.stack([ctx_of(utts[int(rng.integers(len(utts)))], rng) for _ in range(n)])
        lab = np.stack([np.abs(az_g[None] - az[:, None]).argmin(1), np.full(n, int(np.abs(el_g).argmin())),
                        np.abs(di_g[None] - d[:, None]).argmin(1)], 1).astype(np.int32)
        return spc, dist.astype(np.float32), R.mpe_batch(mics).astype(np.float32), lab, az

    return scene
