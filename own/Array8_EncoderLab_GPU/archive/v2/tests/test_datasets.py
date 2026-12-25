"""Run with python -m unittest discover -s tests in the ami-stream environment."""

import io
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.signal import resample_poly

from decoder.array_features import DelayBank
from decoder.speaker import Transcript
from main import parse_args
from preprocess import wolf
from preprocess.input_data import HISTORY, SESSIONS, SR, STEP, geometry, prepare_audio
from tools.evaluate import report


class DatasetTests(unittest.TestCase):
    def test_selection(self):
        default = ("mtsd", tuple(SESSIONS))
        self.assertEqual(parse_args([]), default)
        self.assertEqual(parse_args(["--data", "Multi-Talker-SD"]), default)
        self.assertEqual(parse_args(["--data", "WOLF"]), ("wolf", ("wolf_4",)))
        self.assertEqual(parse_args(["--data", "local"]), ("local", ("local",)))
        self.assertEqual(
            parse_args(["--data", "wolf", "--meeting", "wolf_1"]),
            ("wolf", ("wolf_1",)),
        )
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--data", "wolf", "--meeting", next(iter(SESSIONS))])

    def test_geometry(self):
        self.assertTrue(np.all(geometry(next(iter(SESSIONS)))[:, 0] == 0))
        xyz = geometry("wolf_4")
        self.assertEqual(xyz.shape, (8, 3))
        np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), 0.1, atol=1e-6)
        np.testing.assert_allclose(xyz[:4], -xyz[4:], atol=1e-6)

    def test_wolf_4_steering(self):
        xyz = geometry("wolf_4")
        directions = wolf.seat_directions("wolf_4")
        self.assertEqual(directions.shape, (10, 2))
        np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1)
        # In the array frame +x points left and +y points down in the plan.
        self.assertTrue((directions[:3, 0] > 0).all())
        self.assertTrue((directions[3:7, 1] < 0).all())
        self.assertTrue((directions[7:, 0] < 0).all())
        bank = DelayBank(xyz, "cpu", directions)
        self.assertEqual(bank.index.shape, (8, 10, STEP))
        # A plane wave arrives first at the mics closest to its source.
        # Each seat should line up all eight impulses only in its own beam.
        for seat, direction in enumerate(directions):
            arrival = 100 - np.rint(xyz[:, :2] @ direction * SR / 343).astype(int)
            audio = torch.zeros(8, STEP)
            audio[torch.arange(8), arrival] = 1
            chunk = SimpleNamespace(x=audio, past=torch.zeros(8, HISTORY))
            peaks = bank(chunk).amax(dim=1)
            self.assertEqual(peaks[seat].item(), 1)
            self.assertEqual((peaks == 1).sum().item(), 1)

    def test_other_recordings_keep_default_beams(self):
        self.assertIsNone(wolf.seat_directions("wolf_3"))
        self.assertEqual(DelayBank(geometry("wolf_3"), "cpu").index.shape[1], 12)
        linear = geometry(next(iter(SESSIONS)))
        self.assertEqual(DelayBank(linear, "cpu").index.shape[1], 11)

    def test_array_order_block_boundaries_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            wolf, "DATA_DIR", Path(tmp) / "data"
        ), patch.dict("os.environ", WOLF_ROOT=tmp):
            audio = Path(tmp) / "wolf_4/audio"
            audio.mkdir(parents=True)
            x = np.random.default_rng(0).integers(
                -10000, 10000, size=(240_137, 8), dtype="<i2"
            )
            for i, mono in enumerate(x.T, 1):
                path = audio / f"wolf_4_array{i}.wav"
                with wave.open(str(path), "wb") as out:
                    out.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
                    out.writeframes(mono.tobytes())
            target = prepare_audio("wolf_4")
            with wave.open(str(target)) as f:
                self.assertEqual(f.getparams()[:3], (8, 2, 16000))
                y = np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, 8)
            expected = resample_poly(x.astype(np.float32), 1, 3, axis=0)
            np.testing.assert_array_equal(y, np.rint(expected))
            audio.rename(audio.with_name("offline"))
            self.assertEqual(prepare_audio("wolf_4"), target)

    def diagnostics(self, **options):
        output = io.StringIO()
        with redirect_stdout(output):
            report(
                "session", 0, {"x": Transcript()}, {"x": [np.ones((24, 1))]},
                {"x": [2], "asr": [1]}, **options,
            )
        return output.getvalue()

    def test_optional_reference(self):
        self.assertIn("DER skipped", self.diagnostics())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.rttm"
            path.write_text("SPEAKER session 1 0.00 0.24 <NA> <NA> S1 <NA> <NA>\n")
            self.assertIn("DER 0.0%", self.diagnostics(rttm=path))
