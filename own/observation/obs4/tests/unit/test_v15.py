"""Run explicitly under the OBS4 CPU-only interpreter. No discovery or plugins."""

import sys
import unittest

import numpy as np

from v15 import spatial as sp
from v15.cli import authorize
from v15.context import Context, Transcript
from v15.core import BackendOutput, Config, Engine
from v15.metrics import compare


class Clock:
    now = 0

    def __call__(self):
        return self.now


class SyntheticBackend:
    def __init__(self):
        self.calls = []

    def reset(self):
        self.calls.clear()

    def observe(self, g, n, valid):
        self.calls.append(g.copy())
        p = np.zeros((24, 8), "f")
        p[:, 0] = 0.91
        return BackendOutput(p, np.zeros((3, 512), "f"), None, None)

    def detect(self, a, s):
        return np.full(3, 0.92)


def samples(n):
    return np.random.default_rng(12).normal(0, 0.04, (n, 16)).astype("f")


def run(x, size=700, clock=None, **kwargs):
    backend = SyntheticBackend()
    e = Engine(Config(**kwargs), backend, clock=clock or Clock())
    out = []
    for j in range(0, len(x), size):
        out.extend(e.push(x[j : j + size], j, 0))
    out.extend(e.flush())
    return e, backend, out


class Tests(unittest.TestCase):
    def test_chunks(self):
        x = samples(10001)
        for k in (137, 3840, 9999):
            e, b, out = run(x, k)
            self.assertEqual([p.start for p in out], [0, 3840, 7680])
            self.assertEqual(
                [p.max_source_sample_exclusive for p in out], [5120, 8960, len(x)]
            )
            self.assertEqual(sum(p.end - p.start for p in out), len(x))
            np.testing.assert_array_equal(
                np.concatenate([g[: p.end - p.start, 0] for g, p in zip(b.calls, out)]),
                x[:, 0],
            )
            self.assertFalse(list(e.flush()))
            e.reset()
            self.assertFalse(e.bank.tracks or e.filters or b.calls)
        self.assertEqual(run(x[:1])[2][0].end, 1)

    def test_cutoff(self):
        x = samples(9500)
        for end in [5120, 8960]:
            y = x.copy()
            y[end:] = 0
            a = run(x)[2]
            b = run(y, 9000)[2]
            i = (end - 5120) // 3840
            self.assertEqual(a[i].audio.keys(), b[i].audio.keys())
            for t in a[i].audio:
                np.testing.assert_array_equal(a[i].audio[t], b[i].audio[t])

    def test_holdout(self):
        x = samples(5120)
        y = x.copy()
        y[:, [12, 15]] = 0
        a = run(x)[2][0]
        b = run(y)[2][0]
        for key in ("proposal_hash", "selected", "miss", "directions", "candidate"):
            self.assertEqual(a.trace[key], b.trace[key])
        self.assertTrue(a.trace["proposal_hash"])
        self.assertNotEqual(a.trace["verification"], b.trace["verification"])

    def test_missing(self):
        x = samples(5120)
        x[:, 0] = np.nan
        for v in (x, np.zeros_like(x)):
            p = run(v)[2][0]
            self.assertFalse(p.audio)

    def test_filters(self):
        h = np.array([[1, 1j], [1, -1]], complex)
        x = h[:, None, :] * np.array([1j, 2])[None, :, None]
        self.assertLess(abs(sp.project(x, h[:, :, None])).max(), 1e-4)
        self.assertTrue(np.isfinite(sp.project(x, np.stack([h, h], 2))).all())
        for r in (
            np.zeros((2, 2, 2)),
            np.ones((2, 2, 2)),
            np.tile(np.eye(2), (2, 1, 1)),
        ):
            w, _ = sp.mvdr(r, h)
            np.testing.assert_allclose((w.conj() * h).sum(1), 1, atol=1e-5)
        a = samples(4000)[:, :1]
        a[160] = 1
        z = sp.stft(a)
        np.testing.assert_allclose(
            sp.synthesize(z[:, :, 0], 3840), a[160:, 0], atol=1e-6
        )

    def test_context(self):
        c = Context("text")
        c.add(Transcript(100, 40, 1, "can you help?", 0.98))
        self.assertFalse(c.priors(99, 60, [1, 2]) or c.priors(100, 39, [1, 2]))
        self.assertGreater(c.priors(100, 41, [1, 2])[2], 0)

    def test_scores(self):
        y = np.eye(3, dtype=bool)
        self.assertEqual(compare(y, y, y)["damage"], 0)
        self.assertIsNone(compare(y, y, y)["recovery"])
        self.assertEqual(compare(y, y, np.ones_like(y))["fa_frames"], 6)

    def test_lock(self):
        for config, flag in [({}, True), ({"allow_experiments": True}, False)]:
            with self.assertRaises(PermissionError):
                authorize(config, flag)
        self.assertNotIn("nemo", sys.modules)
        self.assertNotIn("jax", sys.modules)


if __name__ == "__main__":
    unittest.main()
