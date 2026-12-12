"""Regression tests for release patch binding and Appendix A/B coordinate conventions."""

import unittest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_reference import R


class Labels(unittest.TestCase):
    def test_axes_bounds_and_units(self):
        xyz = np.array(
            [
                [1, 0, 0],
                [0, 1, 0],
                [0, -1, 0],
                [-1, 0.0, 0],
                [-1, -0.0, 0],
                [0, 0, 8],
                [0, 0, -0.01],
                [1, 0, 1],
                [1, 0, -1],
            ]
        )
        label, truth = R.source_targets(xyz)
        np.testing.assert_array_equal(label[:, 0], [18, 27, 9, 36, 0, 18, 18, 18, 18])
        np.testing.assert_array_equal(label[:, 1], [8, 8, 8, 8, 8, 16, 0, 12, 4])
        np.testing.assert_allclose(truth[:, 2], np.linalg.norm(xyz, axis=1))
        self.assertEqual(label[5, 2], 11)
        self.assertEqual(label[6, 2], 0)
        for i in range(12):
            self.assertEqual(R.source_targets(np.array([[R.grids()[2][i], 0, 0]]))[0][0, 2], i)
        self.assertEqual((R.NO_AZ, R.NO_EL, R.NO_DI), (37, 17, 12))

    def test_drop_and_midpoint(self):
        import phase_recovery_panels as P

        win = P.windows()[1]
        pool = [np.zeros(R.CTX + 4000, np.int16)]
        batch = R.assemble(np.random.default_rng(901), 4, 32, win, pool, pool, label_rir_support=True)
        np.testing.assert_array_equal(batch["lab"], np.tile((37, 17, 12), (32, 1)))
        self.assertFalse(batch["keep_s"].any())
        for i, mid in enumerate((R.grids()[2][:-1] + R.grids()[2][1:]) / 2):
            pair = np.array([[mid - 1e-6, 0.0, 0.0], [mid + 1e-6, 0.0, 0.0]])
            np.testing.assert_array_equal(R.source_targets(pair)[0][:, 2], [i, i + 1])
        for grid, axis in [(R.grids()[0], 0), (R.grids()[1], 1)]:
            for i, mid in enumerate((grid[:-1] + grid[1:]) / 2):
                d = np.radians([mid - 0.001, mid + 0.001])
                xyz = np.stack(
                    [
                        np.cos(d),
                        np.sin(d) if axis == 0 else np.zeros(2),
                        np.sin(d) if axis == 1 else np.zeros(2),
                    ],
                    axis=1,
                )
                np.testing.assert_array_equal(R.source_targets(xyz)[0][:, axis], [i, i + 1])

    def test_pcm(self):
        from phase_system import normalized_pcm

        for dtype in ("i2", "i4"):
            lim = np.iinfo(dtype)
            pcm = np.array([lim.min, 0, lim.max], dtype=dtype)
            np.testing.assert_allclose(normalized_pcm(pcm), [-1, 0, lim.max / float(-int(lim.min))])
        np.testing.assert_allclose(normalized_pcm(np.array([0, 128, 255], "u1")), [-1, 0, 127 / 128])
        np.testing.assert_array_equal(
            normalized_pcm(np.array([-1.2, 0.0, 1.1], "f4")), [-np.float32(1.2), 0, np.float32(1.1)]
        )

    def test_polar_and_elevation(self):
        _, _, mod, _ = R.import_official()
        xyz = np.array([[1.0, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]])
        polar = mod.convert_mics_to_spherical_coordinates(xyz)
        np.testing.assert_allclose(np.rad2deg(polar[:, 1]), [90, 90, 0, 180])
        np.testing.assert_array_equal(R.source_targets(xyz)[1][:, 1], [0, 0, 90, -90])
        np.testing.assert_allclose(
            R.mpe_batch(xyz[None])[0],
            mod.arbitrary_mic_geometry_embeddings(xyz, embedding_dim=256),
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
