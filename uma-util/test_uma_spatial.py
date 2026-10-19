"""Signal/geometry tests; run: python -m unittest -v test_uma_spatial.py."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from uma_spatial import (geometry, stft, make_srp, pair_features, load_audio,
                         export_gain)


def plane_wave(azimuth, elevation, seconds=.6, fs=16000):
    """Independent time-domain propagation using fractional interpolation.

    Source direction u means travel-time difference tau_m = -r_m dot u / c.
    No use of the estimator's steering vectors to synthesize the test input.
    """
    rng = np.random.default_rng(301)
    n = round(seconds*fs)
    source = signal.sosfilt(signal.butter(6, [400, 3000], fs=fs, btype="bandpass", output="sos"),
                            rng.normal(size=n+400))
    az, el = np.deg2rad([azimuth, elevation])
    u = [np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)]
    tau = -geometry().T @ u / 343.
    t = np.arange(n)+200
    x = np.column_stack([np.interp(t-delay*fs, np.arange(len(source)), source) for delay in tau])
    return x, fs, tau


class SpatialTests(unittest.TestCase):
    def test_known_directions_and_gain_invariance(self):
        pos = geometry()
        for az, el in [(35, 30), (140, 45), (260, 0)]:
            x, fs, _ = plane_wave(az, el)
            doa = make_srp(pos, fs, 512)
            bins = np.arange(10, 112)
            spectra = []
            for gain in [1, 0.001, 17.7827941]:
                doa.locate_sources(stft(x*gain, fs, 512), freq_bins=bins)
                spectra.append(doa.grid.values.copy())
                best = np.argmax(doa.grid.values)
                estimated_az = np.rad2deg(doa.grid.azimuth[best]) % 360
                estimated_el = 90-np.rad2deg(doa.grid.colatitude[best])
                error = abs((estimated_az-az+180)%360-180)
                self.assertLessEqual(error, 5.01)
                self.assertLessEqual(abs(estimated_el-el), 15.01)
            np.testing.assert_allclose(spectra[0], spectra[1], rtol=1e-8, atol=1e-8)
            np.testing.assert_allclose(spectra[0], spectra[2], rtol=1e-8, atol=1e-8)

    def test_tdoa_sign_and_physical_bounds(self):
        x, fs, tau = plane_wave(35, 30)
        pairs, delays, limits, coherence = pair_features(stft(x, fs, 512), geometry(), fs, 512, np.arange(10, 112))
        expected = tau[pairs[:, 0]]-tau[pairs[:, 1]]
        np.testing.assert_allclose(delays, expected, atol=1/fs/4)
        self.assertTrue(np.all(abs(delays) <= limits+1e-12))
        self.assertTrue(np.all((coherence >= 0) & (coherence <= 1+1e-12)))

    def test_planar_front_back_ambiguity(self):
        a, _, _ = plane_wave(35, 30)
        b, _, _ = plane_wave(35, -30)
        np.testing.assert_array_equal(a, b)

    def test_zero_signal(self):
        X = stft(np.zeros((8000, 16)), 16000, 512)
        doa = make_srp(geometry(), 16000, 512)
        doa.locate_sources(X, freq_bins=np.arange(10, 112))
        self.assertTrue(np.isfinite(doa.grid.values).all())
        self.assertLess(np.ptp(doa.grid.values), 1e-12)

    def test_file_order_and_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for ch in range(16, 0, -1):
                sf.write(d/f"test_channel_{ch}_16000Hz.wav", np.full(2000, ch/100), 16000, subtype="FLOAT")
            x, fs, _ = load_audio(d)
            np.testing.assert_allclose(x[0], np.arange(1, 17)/100)
            self.assertEqual(fs, 16000)
            sf.write(d/"test_channel_16_16000Hz.wav", np.zeros(1999), 16000)
            with self.assertRaises(ValueError):
                load_audio(d)

    def test_gain_export_and_clipping_rejection(self):
        x, fs, _ = plane_wave(35, 30)
        x *= .001
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            export_gain(x, fs, out, 25)
            y, rate = sf.read(out/"listening_16ch.wav", always_2d=True)
            self.assertEqual(rate, fs)
            np.testing.assert_array_equal(y, (x*10**(25/20)).astype(np.float32))
            with self.assertRaises(ValueError):
                export_gain(x, fs, out, 100)


if __name__ == "__main__":
    unittest.main()
