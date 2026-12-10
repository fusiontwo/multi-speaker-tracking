"""Regression for source-1 paired visits with an unchanged enrollment."""
from pathlib import Path
import sys
import unittest

PARENT = Path(__file__).resolve().parents[1] / "audit/spatex-full-pair-training"
sys.path[:0] = [str(PARENT / "direction"), str(PARENT)]
from enrolled_activity import paired_batch
from shared import route


class PairedSupervisionTest(unittest.TestCase):
    def test_waveform_follows_direction_and_activity_follows_enrollment(self):
        images = [[0, 1, 1, 0], [1, 0, 0, 1]]
        cues = [10, 90]
        scene = dict(images=images, cues=cues, batch=dict(target=images[:1], enrollment="speaker0"))
        for target in range(2):
            legacy = route(scene, target)
            # This is the unpatched trainer's fallback activity reference.
            self.assertEqual(legacy["target"] == scene["batch"]["target"], target == 0)
            corrected = paired_batch(scene, target)
            self.assertEqual(corrected["target"], legacy["target"])
            self.assertEqual(corrected["azim_vec"], cues[target:target+1])
            self.assertEqual(corrected["enrolled_activity_target"], images[:1])
            self.assertEqual(corrected["enrollment"], "speaker0")
        self.assertEqual(scene["batch"]["target"], images[:1])


if __name__ == "__main__":
    unittest.main()
