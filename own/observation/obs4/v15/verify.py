"""One-shot held microphone test. No least squares on scored observations."""

from dataclasses import dataclass

import numpy as np

from .spatial import EPS, steering, stft, transfer


@dataclass(frozen=True)
class Proposal:
    start: int
    end: int
    ref: int
    channels: tuple
    a: np.ndarray
    b: np.ndarray
    primary: float
    second: float
    provenance: str
    possible_leak: float
    track: int | None


@dataclass(frozen=True)
class Verification:
    verdict: str
    reason: str
    gain: float = 0
    phase: float = 0
    duplicate: float = 0
    speech: float = 0
    uncertainty: float = 1
    channel_gains: tuple = ()
    channel_phases: tuple = ()
    delay_samples: tuple = ()


def spec(w):
    return stft(np.pad(w[:, None], ((160, 3840 - len(w)), (0, 0))))[:, :, 0]


def duplicate_score(a, b, max_lag=16):
    """Normalized correlation on B-active frames, including small propagation delays."""
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("unaligned duplicate test")
    frame = np.pad(b, (0, -len(b) % 160)).reshape(-1, 160)
    energy = (frame**2).sum(1)
    if energy.max() <= EPS:
        return 0.0
    mask = np.repeat(energy > energy.max() * 1e-4, 160)[: len(b)]
    y = b[mask].astype("d")
    delay = min(max_lag, len(a) - 1)
    shifted = np.lib.stride_tricks.sliding_window_view(np.pad(a, delay), len(a))[
        :, mask
    ].astype("d")
    corr = abs(shifted @ y) / np.sqrt(np.maximum(1e-24, (shifted**2).sum(1) * (y @ y)))
    return float(corr.max().clip(0, 1))


class Verifier:
    def __init__(self, xyz, ref, c):
        self.xyz = xyz
        self.ref = ref
        self.c = c
        self.cal = {}
        self.used = -1
        self._ring = np.empty((5120, len(xyz)), "f")
        self._pending = {}

    def ingest(self, offset, v):
        self._ring[offset : offset + len(v)] = v

    def reserve(self, start, n, fill):
        if len(self._pending) >= self.c.queue:
            raise BufferError("verification backlog")
        self._pending[start] = self._ring[:n].copy()
        self._ring[: fill - n] = self._ring[n:fill]

    def take(self, start):
        return self._pending.pop(start)

    def discard(self, start):
        self._pending.pop(start, None)

    def solo(self, key, v, reference):
        if (
            self.c.verification == "past"
            and np.isfinite(v).all()
            and len(v) == 3840
            and (np.mean(v**2, axis=0) > EPS).all()
        ):
            z = stft(np.pad(np.column_stack([reference, v]), ((160, 0), (0, 0))))
            self.cal[key] = transfer(z, np.zeros((161, 1 + v.shape[1]), complex))[:, 1:]

    def check(self, p, v, key):
        if p.start <= self.used:
            raise ValueError("repeated verification")
        self.used = p.start
        if (
            p.end - p.start != len(p.a)
            or len(p.a) != len(p.b)
            or not np.isfinite(p.a).all()
            or not np.isfinite(p.b).all()
        ):
            raise ValueError("invalid proposal")
        if self.c.verification == "none":
            return Verification("accept", "unverified control")
        if (
            not len(self.xyz)
            or v is None
            or v.shape != (len(p.a), len(self.xyz))
            or len(v) < 320
            or not np.isfinite(v).all()
            or np.any(np.mean(v**2, 0) < EPS)
        ):
            return Verification("defer", "missing")
        if not np.isfinite([p.primary, p.second]).all():
            return Verification("defer", "unknown direction")
        a, b = map(spec, [p.a, p.b])

        def predict(z, angle, k):
            h = self.cal.get(k)
            if h is None:
                h = steering(self.xyz, angle, self.ref)
            return z[:, :, None] * h[:, None, :]

        y = stft(np.pad(v, ((160, 3840 - len(v)), (0, 0))))
        err = y - predict(a, p.primary, key)
        addition = predict(b, p.second, p.track)

        def power(x):
            return float(np.sum(abs(x) ** 2))

        norm = power(err)
        if power(b) < EPS or norm < EPS:
            return Verification("defer", "insufficient residual")
        gain = 1 - power(err - addition) / norm
        phase = float(
            np.vdot(addition, err).real / np.sqrt(power(addition) * norm + EPS)
        )
        copy = duplicate_score(p.a, p.b, self.c.duplicate_lag)
        speech = power(b[5:81]) / max(power(b), EPS)
        unc = max(p.possible_leak, min(1.0, norm / (power(y) + EPS)))
        # Inspect disagreement at the original geometry/RTF. Never shift, rescale
        # or refit a hypothesis to improve its held-out residual.
        axes = (0, 1)
        before = np.sum(abs(err) ** 2, axis=axes, dtype=np.float64)
        after = np.sum(abs(err - addition) ** 2, axis=axes, dtype=np.float64)
        added = np.sum(abs(addition) ** 2, axis=axes, dtype=np.float64)
        gains = 1 - after / np.maximum(before, EPS)
        cross = (err * addition.conj()).sum(axis=1, dtype=np.complex128)
        phases = cross.real.sum(0) / np.sqrt(before * added + EPS)
        lag = np.arange(-self.c.delay_search, self.c.delay_search + 1)
        correlations = np.fft.irfft(cross, n=320, axis=0)[lag]
        delay = lag[correlations.argmax(axis=0)]

        def result(verdict, reason):
            return Verification(
                verdict,
                reason,
                gain,
                phase,
                copy,
                speech,
                unc,
                tuple(map(float, gains)),
                tuple(map(float, phases)),
                tuple(map(int, delay)),
            )

        if copy >= self.c.max_copy:
            return result("reject", "duplicate")
        if gain <= 0 or phase <= 0:
            return result("reject", "transfer mismatch")
        if np.any(before < EPS) or np.any(added < EPS):
            return result("defer", "unobservable transfer")
        if np.any(gains <= 0) or np.any(phases <= 0):
            return result("defer", "channel disagreement")
        if np.any(abs(delay) > self.c.max_delay_error):
            return result("defer", "delay mismatch")
        if (
            gain < self.c.min_gain
            or phase < self.c.min_phase
            or speech < self.c.min_speech
        ):
            return result("defer", "weak evidence")
        return result("accept", "consistent")
