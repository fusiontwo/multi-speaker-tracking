"""Block DSP. All channel indices here are local to G, reference first."""

from dataclasses import dataclass

import numpy as np

from models.spatial import A, bank, directional, spectrum

EPS = 1e-9
WINDOW = np.sqrt(np.hanning(321)[:-1])
FREQ = np.fft.rfftfreq(320, 1 / 16000)


def stft(x, right=None):
    """[160 left + 3840 body,C] -> [161,25,C], right boundary is at most 160 already received samples."""
    if len(x) != 4000:
        raise ValueError("need 160 past + 3840 body")
    a = np.pad(x, ((0, 160), (0, 0)))
    if right is not None:
        if len(right) > 160:
            raise ValueError("excess context")
        a[4000 : 4000 + len(right)] = right
    w = np.lib.stride_tricks.sliding_window_view(a, 320, axis=0)[::160]
    return np.fft.rfft(w * WINDOW, axis=-1).transpose(2, 0, 1).astype("complex64")


def synthesize(z, n):
    frames = np.fft.irfft(z.T, n=320) * WINDOW
    y = np.zeros(160 * (len(frames) + 1))
    d = np.zeros_like(y)
    for j, f in enumerate(frames):
        i = j * 160
        y[i : i + 320] += f
        d[i : i + 320] += WINDOW**2
    return (y[160 : 160 + n] / np.maximum(EPS, d[160 : 160 + n])).astype("f")


def steering(xyz, angle, ref):
    # Relative pressure phase, same virtual 2 m sphere as the OBS4 scout.
    a = np.deg2rad(angle)
    pos = 2 * np.array([np.cos(a), np.sin(a), 0])
    delay = (np.linalg.norm(xyz - pos, axis=1) - np.linalg.norm(ref - pos)) / 343
    return np.exp(-2j * np.pi * FREQ[:, None] * delay).astype("complex64")


def project(x, h, ridge=1e-5):
    """Regularized projection, including rank-deficient multi-speaker H[F,C,K]."""
    hh = h.conj().swapaxes(1, 2)
    gram = hh @ h + ridge * np.eye(h.shape[-1])
    try:
        left = np.linalg.solve(gram, hh)
    except np.linalg.LinAlgError:
        left = np.linalg.pinv(h, rcond=1e-4)
    return (x - (h @ left @ x.swapaxes(1, 2)).swapaxes(1, 2)).astype(x.dtype)


def covariance(x):
    return x.swapaxes(1, 2) @ x.conj() / x.shape[1]


def transfer(x, fallback):
    r = covariance(x[:, :-1])
    return np.where(
        r[:, 0:1, 0].real > 1e-6, r[:, :, 0] / (r[:, 0:1, 0].real + EPS), fallback
    )


def das(h):
    return h / np.maximum((abs(h) ** 2).sum(1, keepdims=True), EPS)


def mvdr(r, h, loading=0.02):
    power = np.trace(r, axis1=1, axis2=2).real / h.shape[1]
    mat = r + np.eye(h.shape[1]) * (loading * power + EPS)[:, None, None]
    w = das(h)
    try:
        q = np.linalg.solve(mat, h[..., None])[..., 0]
        denom = (h.conj() * q).sum(1).real
        ok = (
            (power > EPS)
            & (denom > EPS)
            & (np.linalg.cond(mat) < 1e6)
            & np.isfinite(q).all(1)
        )
        w[ok] = q[ok] / denom[ok, None]
        return w, int((~ok).sum())
    except np.linalg.LinAlgError:
        return w, len(h)


def apply(x, w):
    return (x * w.conj()[:, None, :]).sum(-1)


@dataclass
class Filter:
    weights: np.ndarray
    tail: np.ndarray
    end: int


def render(x, w, start, n, old=None):
    # Reuse last half-frame in the next OLA. Crossfade only within continuous tracks.
    z = apply(x, w)
    if old is not None and old.end == start:
        z[:, 0] = old.tail
        z[:, 1] = 0.5 * (apply(x[:, 1:2], old.weights)[:, 0] + z[:, 1])
    return synthesize(z, n), Filter(w.copy(), z[:, -1].copy(), start + n)


@dataclass
class Evidence:
    x: np.ndarray
    residual: np.ndarray
    primary: float
    second: float
    features: np.ndarray
    confidence: float
    h: np.ndarray
    provenance: str
    directions: list
    covariance: np.ndarray
    active_directions: list


def observe(pcm, xyz, valid, profiles, previous, right=None):
    x = stft(pcm, right)
    x[:, :, ~valid] = 0
    ids = np.flatnonzero(valid)
    z = spectrum(pcm[None, 160:, :][:, :, ids])
    maps = directional(z, bank(xyz[ids]))[0]
    first = int(maps[:, 0].argmax())
    a = float(A[first])
    ha = steering(xyz, a, xyz[0])
    learned = profiles and profiles[0] is not None
    if learned:
        ha = profiles[0]
    ha = ha * valid
    # Geometric cold start for active slots without reliable solo history.
    order = np.argsort(-maps[:, 4])
    secondary = [float(A[i]) for i in order if abs((A[i] - a + 180) % 360 - 180) >= 20]
    cols = [ha] + [
        (u if u is not None else steering(xyz, secondary[j], xyz[0])) * valid
        for j, u in enumerate(profiles[1:])
    ]
    residual = project(x, np.stack(cols, axis=-1))

    def srp(v):
        q = v[4:79:3, :, ids]
        ph = q / (abs(q) + 1e-6)
        h = np.stack([steering(xyz[ids], b, xyz[0])[4:79:3] for b in A], -1)
        return (abs(ph @ h.conj()) ** 2).mean((0, 1)) / len(ids) ** 2

    raw = srp(x)
    rem = srp(residual)
    order = np.argsort(-rem)
    candidates = [float(A[b]) for b in order if abs((A[b] - a + 180) % 360 - 180) >= 20]
    b = candidates[0]
    r = covariance(x[:, :-1])
    cross = x[:, :, ids] * x[:, :, 0:1].conj()
    ipd = cross / (abs(cross) + EPS)
    coherence = abs(cross.mean(1)) / np.sqrt(
        (abs(x[:, :, ids]) ** 2).mean(1) * (abs(x[:, :, 0:1]) ** 2).mean(1) + EPS
    )
    ratio = (abs(residual) ** 2).sum() / (EPS + (abs(x) ** 2).sum())
    sep = np.mean(
        1 - abs((das(ha).conj() * steering(xyz, b, xyz[0])).sum(1)).clip(0, 1)
    )
    motion = 0 if previous is None else abs((a - previous + 180) % 360 - 180) / 180
    confidence = float(
        np.clip(sep * coherence.mean() * (1 - motion) * min(1, len(ids) / 4), 0, 1)
    )
    traditional = [
        ipd.real.mean(),
        ipd.imag.mean(),
        coherence.mean(),
        coherence.std(),
        raw.max(),
        raw.std(),
        maps[:, 0].max(),
        motion,
    ]
    extra = [
        ratio,
        rem.max(),
        rem.std(),
        maps[:, 4].max(),
        maps[:, 5].max(),
        sep,
        float(bool(learned)),
        confidence,
    ]
    return Evidence(
        x,
        residual,
        a,
        b,
        np.array(traditional + extra, "f"),
        confidence,
        ha,
        "solo_rtf" if learned else "geometry",
        candidates[:7],
        r,
        secondary[:7],
    )


@dataclass(frozen=True)
class Action:
    mode: str
    channels: tuple
    suppression: float
    features: tuple


def choices(s, xyz, valid, k, method, rng):
    ids = np.flatnonzero(valid)
    k = min(k, len(ids))
    hb = steering(xyz, s.second, xyz[0])
    energy = (abs(s.x) ** 2).mean((0, 1))
    floor = np.percentile((abs(s.x) ** 2).mean(0), 20, axis=0)
    snr = np.log1p(energy / (floor + EPS))

    def quality(ix):
        a = s.h[:, ix]
        b = hb[:, ix]
        contrast = 1 - abs((das(b).conj() * a).sum(1)) ** 2 / (
            np.mean(abs(a) ** 2, axis=1) + EPS
        )
        aperture = np.linalg.norm(xyz[ix, None] - xyz[ix][None], axis=-1).mean()
        return [float(contrast.mean()), float(aperture), float(snr[ix].mean())]

    def greedy(weight):
        used = [0]
        while len(used) < k:

            def score(i):
                c, d, q = quality(used + [i])
                return weight * c + d + 0.02 * q

            used.append(max((i for i in ids if i not in used), key=score))
        return used

    fixed = list(ids[np.arange(k) * len(ids) // k])
    if method == "random":
        sets = [[0, *rng.choice(ids[1:], k - 1, replace=False)]]
    elif method == "snr":
        sets = [[0, *ids[1:][np.argsort(-snr[ids[1:]])[: k - 1]]]]
    elif method == "all":
        sets = [list(ids)]
    elif method == "fixed":
        sets = [fixed]
    elif method == "dynamic":
        sets = [greedy(1), greedy(0.15), fixed]
    else:
        raise ValueError(method)
    out = []
    for mode, group, strength in [("basic", sets[0], 0.0)] + [
        ("enhanced", g, t) for g in sets for t in (0.35, 0.9)
    ]:
        ix = tuple(sorted(map(int, group)))
        action = Action(
            mode,
            ix,
            strength,
            tuple(
                quality(list(ix))
                + [
                    s.confidence,
                    len(ix) / 16,
                    strength,
                    float(mode == "enhanced"),
                    *s.features,
                ]
            ),
        )
        if action not in out:
            out.append(action)
    return out


def separate(s, xyz, action, history, residual_only=False, loading=0.02):
    ids = list(action.channels)
    h = steering(xyz, s.second, xyz[0])
    w = np.zeros_like(h)
    failures = 0
    if action.mode == "basic":
        w[:, ids] = das(h[:, ids])
    else:
        # Suppress the observed dominant subspace, regularize with past mixture covariance.
        interference = covariance(s.x - s.residual)
        r = action.suppression * interference + (1 - action.suppression) * history
        w[:, ids], failures = mvdr(r[:, ids][:, :, ids], h[:, ids], loading)
    return (s.residual if residual_only else s.x), w, failures


class NeuralMask:
    """Optional trained TorchScript TF mask [1,F,T,2C] -> [1,F,T] for MVDR."""

    def __init__(self, path, device):
        import torch

        self.net = torch.jit.load(path, map_location=device).eval()
        self.device = device

    def weights(self, x, h):
        import torch

        with torch.inference_mode():
            inp = torch.as_tensor(
                np.concatenate([x.real, x.imag], 2)[None], device=self.device
            )
            mask = self.net(inp).cpu().numpy()
        if (
            mask.shape != (1, *x.shape[:2])
            or not np.isfinite(mask).all()
            or mask.min() < 0
            or mask.max() > 1
        ):
            raise ValueError("invalid mask")
        return mvdr(covariance(x * np.sqrt(1 - mask[0, ..., None])), h)
