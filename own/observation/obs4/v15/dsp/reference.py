"""Golden vectors for one TF frame per call. Never loads any device SDK."""

import numpy as np


def step(cov, x, valid, steer, decay):
    x = np.where(valid, x, 0)
    if not 0 <= decay < 1:
        raise ValueError("decay")
    if not (np.all(abs(x) <= 1e18) and np.all(abs(steer) <= 1e18)):
        raise ValueError("invalid spectrum or steering")
    cov = np.where(
        valid[:, None] & valid[None, :],
        decay * cov + (1 - decay) * x[:, :, None] * x[:, None, :].conj(),
        0,
    )
    z = x * x[:, :1].conj()
    ipd = z / (abs(z) + 1e-9)
    power = np.diagonal(cov, axis1=1, axis2=2).real
    coherence = abs(cov[:, :, 0]) / np.hypot(
        np.sqrt(power) * np.sqrt(power[:, :1]), 1e-6
    )
    q = x * steer.conj()
    score = (abs((q / (abs(q) + 1e-9)).sum(-1)) ** 2).mean(1) / max(1, valid.sum()) ** 2
    if valid.sum() < 2:
        score.fill(0)
    return cov, np.stack([ipd.real, ipd.imag, coherence], -1), score


def vectors():
    x = np.array(
        [[[1, 1j, 1 - 1j], [2j, 1 + 2j, 0]], [[1j, 1, 0], [0, 1, -1j]]],
        dtype="complex64",
    )
    h = np.array([np.ones_like(x[0]), x[0]], dtype="complex64")
    valid = np.array([[1, 1, 1], [1, 0, 1]], bool)
    r = np.zeros((2, 3, 3), "complex64")
    out = []
    for block, v in zip(x, valid):
        r, p, s = step(r, block, v, h, 0.75)
        out.append((r, p, s))
    cov, pair, score = map(np.stack, zip(*out))
    return dict(x=x, h=h, valid=valid, cov=cov, pair=pair, score=score)


def save(root):
    d = vectors()
    np.savez(root / "golden.npz", **d)
    with (root / "golden.h").open("x") as f:
        for key, v in d.items():
            a = np.ascontiguousarray(v)
            if np.iscomplexobj(a):
                a = a.view("float32")
            f.write(
                "static const float golden_"
                + key
                + "[]={"
                + ",".join(str(float(t)) for t in a.flat)
                + "};\n"
            )
