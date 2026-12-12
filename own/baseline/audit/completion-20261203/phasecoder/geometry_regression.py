"""Exercise both position layouts at the real forward function's patch-add boundary."""
from pathlib import Path
import sys
import unittest

AUDIT = Path(__file__).resolve().parent
sys.path.insert(0, str(AUDIT))
import alignment
from minimal import R, np, jnp


class StopAtGeometry(Exception):
    pass


class GeometryTap:
    num_cls_tokens = 1
    embedding_dim = 2
    class cls_tokens:
        value = jnp.zeros((1, 1, 2))

    def proj_layer(self, patches):
        return jnp.zeros((patches.shape[0], patches.shape[1], self.embedding_dim))

    def sin_embedding_layer_frames(self, hidden, channels, length):
        self.patches = np.asarray(hidden[0, 1:, 0])
        raise StopAtGeometry


class PatchBindingTest(unittest.TestCase):
    def test_binding_matches_audio_channel_after_flattening(self):
        frames, channels = 33, 4
        acoustic = jnp.zeros((1, frames, 129, channels*2))
        geometry = jnp.repeat(jnp.arange(channels)[None, :, None], 2, axis=2)
        expected = np.tile(np.arange(channels), frames)
        saved = R.MIC_LAYOUT
        try:
            for layout, mismatches in (("repeat", 96), ("tile", 0)):
                R.MIC_LAYOUT = layout
                tap = GeometryTap()
                with self.assertRaises(StopAtGeometry):
                    R.forward_logits(tap, acoustic, geometry)
                self.assertEqual(np.count_nonzero(tap.patches != expected), mismatches)
        finally:
            R.MIC_LAYOUT = saved

    def test_common_phase_rotation_in_diagnostic_path(self):
        alignment.regress()


if __name__ == "__main__":
    unittest.main()
