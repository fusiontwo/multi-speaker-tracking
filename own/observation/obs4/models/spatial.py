"""Block-synchronous directional bank. No labels are used for action selection."""

import numpy as np
from scipy.fft import rfft

F = np.arange(5, 64, 3)
A = np.arange(36) * 10
UMA = (
    np.array(
        [
            [1, -3],
            [3, -3],
            [1, -1],
            [3, -1],
            [1, 1],
            [3, 1],
            [1, 3],
            [3, 3],
            [-3, 3],
            [-1, 3],
            [-3, 1],
            [-1, 1],
            [-3, -1],
            [-1, -1],
            [-3, -3],
            [-1, -3],
        ],
        "f",
    )
    * 0.021
)
UMA = np.c_[UMA, np.zeros(16, "f")]


def bank(xyz, dist=2.0, angles=A):
    u = np.deg2rad(angles)
    pos = dist * np.stack([np.cos(u), np.sin(u)], 1)
    tau = (np.linalg.norm(pos[:, None] - xyz[None, :, :2], axis=2) - dist) / 343
    return np.exp(-2j * np.pi * (16000 / 256) * F[:, None, None] * tau.T).astype(
        "complex64"
    )


def groups(n, k):
    if n == 16:
        g = np.array([[1, 7, 8, 14], [0, 5, 9, 12], [3, 6, 10, 15], [2, 4, 11, 13]])
        if k == 2:
            return g[:, [0, 2]]
        if k == 4:
            return g
        if k == 8:
            return np.vstack([g[:2].ravel(), g[[0, 2]].ravel(), g[[0, 3]].ravel()])
    if k == n:
        return np.arange(n)[None, :]
    if n == 7:
        return np.array([[0, 1, 3, 5], [0, 2, 4, 6]])
    return np.array([np.arange(0, n, n // k) + i for i in range(n // k)])


def select(x, k, method):
    n = x.shape[-1]
    g = groups(n, k)
    if method == "fixed":
        return np.tile(g[0], (len(x), 1))
    if method == "energy":
        return np.argsort(-(x**2).mean(1), axis=1)[:, :k]
    if method == "random":
        return g[np.random.default_rng(44).integers(len(g), size=len(x))]
    # Scout two separated subwindows of the current PCM block. Prefer coherent but non-redundant pairs.
    u = x.reshape(len(x), -1, 256, n)[:, [1, 6, 9, 13]]
    z = rfft(u * np.hanning(256).astype("f")[None, None, :, None], axis=2)[:, :, F[::3]]
    z = z / np.sqrt((abs(z) ** 2).sum(1, keepdims=True) + 1e-13)
    p = (z[:, :, :, g] * z[:, :, :, np.roll(g, 1, axis=1)].conj()).sum(1)
    rho = (abs(p) ** 2).clip(0, 1)
    return g[(rho * (1 - rho)).mean((1, 3)).argmax(1)]


def spectrum(x):
    x = x.reshape(len(x), 15, 256, -1)
    return (
        rfft(x * np.hanning(256).astype("f")[None, None, :, None], axis=2)[:, :, F]
        .transpose(0, 2, 1, 3)
        .copy()
    )


def directional(z, h, dominant=None):
    # z [block,f,time,mic] h [f,mic,az] or [block,f,mic,az]
    k = z.shape[-1]
    h = h / np.sqrt((abs(h) ** 2).sum(-2, keepdims=True) + 1e-9)
    e = (abs(z) ** 2).sum(-1, keepdims=True)
    norm = z / np.sqrt(e + 1e-12 + e.mean((1, 2), keepdims=True) * 1e-3)
    b = norm @ h.conj()
    p = abs(b) ** 2
    mean = p.mean((1, 2))
    d = mean.argmax(1) if dominant is None else dominant
    ii = np.arange(len(z))
    hh = np.broadcast_to(h, (len(z),) + h.shape[-3:])
    a = hh[ii, :, :, d]
    corr = a[:, :, None, :] @ hh.conj()
    eta = np.maximum(0, 1 - abs(corr) ** 2)
    r = b - b[ii, :, :, d][..., None] * corr
    res = abs(r) ** 2 / (eta + 0.04)
    residual = (abs(norm) ** 2).sum(-1, keepdims=True) - p[ii, :, :, d][..., None]
    return np.stack(
        [
            mean,
            (p**4).mean((1, 2)),
            p[:, :9].mean((1, 2)),
            p[:, 9:].mean((1, 2)),
            res.mean((1, 2)),
            (res / (residual + 0.08)).mean((1, 2)),
            (res**3).mean((1, 2)),
            eta.mean((1, 2)),
            np.broadcast_to(np.log10(e.mean((1, 2)) + 1e-10), mean.shape),
            np.broadcast_to(mean.max(1, keepdims=True), mean.shape),
        ],
        2,
    ).astype("f")


def observe(x, xyz, k=4, method="adaptive", dist=2.0):
    idx = select(x, k, method)
    z = spectrum(np.take_along_axis(x, idx[:, None, :], axis=2))
    h = bank(xyz, dist).transpose(1, 0, 2)[idx].transpose(0, 2, 1, 3)
    return directional(z, h)
