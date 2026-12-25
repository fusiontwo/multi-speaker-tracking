import tempfile
import unittest
import wave
from collections import deque
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

from decoder.speaker import SpatialDecoder
from encoder.mic_geometry import arbitrary_mic_geometry_embeddings
from main import parse_args
from preprocess.arrays import SAMPLES
from preprocess.input_data import geometry, stream, duration
from tools.analyze_phase import auc, clean_indices, probe
from tools.csv_log import TurnLogs
from tools.native_words import timed_words
from tools.trace_io import Trace


class PhaseOnlyTests(unittest.TestCase):
    def test_spatial_fingerprint_is_phasecoder(self):
        decoder = SpatialDecoder.__new__(SpatialDecoder)
        decoder.hold = torch.tensor(0)
        decoder.recent = deque(maxlen=4)
        decoder.silent = 0
        decoder.match = Mock()
        x = torch.arange(256, dtype=torch.float32)
        decoder.combine(x, torch.ones(24), Trace())
        torch.testing.assert_close(decoder.match.call_args.args[0], x / x.norm())

    def test_array_selection_and_centroid(self):
        for dataset, key in SAMPLES.items():
            self.assertEqual(parse_args(["--data", dataset]), (dataset, (key,)))
            xyz = geometry(key)
            self.assertEqual(len(xyz), 7 if dataset in ("libricss", "notsofar") else 8)
            mpe = arbitrary_mic_geometry_embeddings(xyz)
            self.assertTrue(np.isfinite(mpe).all())
            if len(xyz) == 7:
                np.testing.assert_array_equal(mpe[0], np.zeros(256))
                self.assertTrue((np.linalg.norm(mpe[1:], axis=1) > 0).all())

    def test_channels_without_repetition(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "audio.wav"
            x = np.tile(np.arange(7, dtype="<i2"), (3840, 1))
            with wave.open(str(path), "wb") as f:
                f.setparams((7, 2, 16000, 0, "NONE", ""))
                f.writeframes(x.tobytes())
            self.assertEqual(duration(path, 7), 3840)
            with self.assertRaises(ValueError):
                duration(path, 8)
            c = next(stream(path, 0, 1, "cpu", 7))
            np.testing.assert_array_equal(c.pcm.numpy(), x.T)
            self.assertEqual(c.past.shape, (7, 353))

    def test_clean_reference_only(self):
        a = np.zeros((2, 24 * 5), int)
        a[0, : 2 * 24] = 1
        a[1, 40:72] = 1
        a[0, 72:84] = 1
        a[1, 84:96] = 1
        self.assertEqual([v.tolist() for v in clean_indices(a)], [[0], [2]])

    def test_speaker_auc(self):
        self.assertEqual(auc([0.1, 0.1], [0.1]), 0.5)
        labels = np.tile([0, 1], 50)
        r = np.eye(2, dtype=int)[labels].T.repeat(24, axis=1)
        vec = np.eye(2)[labels]
        scores = probe(
            "fixture", r, ["a", "b"], {"perfect": vec, "collapsed": np.ones_like(vec)}
        )
        self.assertEqual([row["auc"] for row in scores], [1.0, 0.5])

    def test_time_vote_and_unknown(self):
        hyp = np.zeros((96, 8))
        hyp[10:20, 3] = 0.9
        words = [{"emit_grid_s": 0.01}, {"emit_grid_s": 0.73}]
        self.assertEqual(timed_words(words, hyp), ["UNK", "S4"])

    def test_archive_paired_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("run.json", "words.csv", "context_log.csv", "activity.npz"):
                (root / name).write_text(name)
            logger = TurnLogs(["spatial"], root)
            logger.files["spatial"].close()
            (archive,) = root.glob("previous_*")
            self.assertEqual(len(list(archive.iterdir())), 4)
            self.assertFalse((root / "run.json").exists())


if __name__ == "__main__":
    unittest.main()
