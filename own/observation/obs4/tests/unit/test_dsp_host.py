"""Small host-only C99 unit. Build the audited arithmetic file, no SDK or backend."""

import ctypes as ct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from v15.dsp.reference import step, vectors


class State(ct.Structure):
    _fields_ = [
        ("cov", ct.c_float * (161 * 16 * 16 * 2)),
        ("bins", ct.c_int),
        ("channels", ct.c_int),
    ]


class HostDSP(unittest.TestCase):
    def test_complex_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "host.so"
            subprocess.run(
                [
                    "/usr/bin/cc",
                    "-std=c99",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fPIC",
                    "-shared",
                    "v15/dsp/spatial.c",
                    "-lm",
                    "-o",
                    str(lib),
                ],
                check=True,
            )
            dsp = ct.CDLL(str(lib))
            dsp.obs_reset.argtypes = [ct.POINTER(State), ct.c_int, ct.c_int]
            dsp.obs_step.argtypes = [
                ct.POINTER(State),
                ct.c_void_p,
                ct.c_uint16,
                ct.c_float,
                ct.c_void_p,
                ct.c_int,
                ct.c_void_p,
                ct.c_void_p,
            ]
            state = State()
            d = vectors()
            self.assertEqual(dsp.obs_reset(ct.byref(state), 162, 3), -1)
            self.assertEqual(dsp.obs_reset(ct.byref(state), 2, 3), 0)
            cov = (
                np.ctypeslib.as_array(state.cov).view("complex64").reshape(161, 16, 16)
            )
            pair = np.empty((2, 3, 3), "f")
            scores = np.empty(2, "f")

            def push(x, v):
                mask = sum(1 << i for i, k in enumerate(v) if k)
                return dsp.obs_step(
                    ct.byref(state),
                    x.ctypes.data,
                    mask,
                    0.75,
                    d["h"].ctypes.data,
                    2,
                    pair.ctypes.data,
                    scores.ctypes.data,
                )

            for j, (x, v) in enumerate(zip(d["x"], d["valid"])):
                self.assertEqual(push(x, v), 0)
                for actual, name in [
                    (cov[:2, :3, :3], "cov"),
                    (pair, "pair"),
                    (scores, "score"),
                ]:
                    np.testing.assert_allclose(actual, d[name][j], atol=2e-5)
            before = cov.copy()
            x = d["x"][1].copy()
            x[:, 0] = np.nan
            self.assertEqual(push(x, [1, 1, 1]), -2)
            np.testing.assert_array_equal(cov, before)
            v = np.array([False, True, True])
            expected = step(cov[:2, :3, :3].copy(), x, v, d["h"], 0.75)
            self.assertEqual(push(x, v), 0)
            np.testing.assert_allclose(pair, expected[1], atol=2e-5)
            np.testing.assert_allclose(scores, expected[2], atol=2e-5)
            self.assertEqual(dsp.obs_reset(ct.byref(state), 2, 3), 0)
            self.assertFalse(cov.any())
            # A finite complex cross-product can overflow when squared again.
            loud = np.full((2, 3), 1e12 + 1e12j, dtype="complex64")
            self.assertEqual(push(loud, [1, 1, 1]), 0)
            self.assertTrue(np.isfinite(pair).all())
            np.testing.assert_allclose(pair[:, :, 0], 1, atol=2e-5)
            np.testing.assert_allclose(pair[:, :, 2], 1, atol=2e-5)
            with np.errstate(over="raise", invalid="raise"):
                ref = step(
                    np.zeros((2, 3, 3), "complex64"),
                    loud,
                    np.ones(3, bool),
                    d["h"],
                    0.75,
                )
            np.testing.assert_allclose(pair, ref[1], atol=2e-5)
