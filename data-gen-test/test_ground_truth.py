import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

import conference as c
import export_ground_truth as gt


class GroundTruthTests(unittest.TestCase):
    def test_overlap_export_keeps_both_speakers_and_excludes_same_speaker(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [dict(speaker="speaker_03", start=1., end=5.),
                    dict(speaker="speaker_02", start=4.6, end=8.),
                    dict(speaker="speaker_02", start=7., end=9.)]
            result = gt.write_overlaps(Path(directory) / "overlap.csv", rows, "test")
            self.assertEqual(len(result), 1)
            self.assertAlmostEqual(result[0]["duration"], .4)
            self.assertEqual((result[0]["speaker_a"], result[0]["speaker_b"]), ("speaker_03", "speaker_02"))

    def test_normalization_preserves_words_and_flags_are_not_fabricated(self):
        self.assertEqual(gt.normalize("I'm, uh… <inaudible> YETI’s e-commerce 2021!"),
                         "i'm uh yeti's e commerce 2021")

    def test_estimated_timing_finds_known_delay_and_rejects_silence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            envelope = np.random.default_rng(4).uniform(.01, .2, 100)
            reference = np.repeat(envelope, 960) * np.sin(2 * np.pi * 400 * np.arange(96000) / 48000)
            track = root / "track.wav"
            with wave.open(str(track), "wb") as wav:
                wav.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
                wav.writeframes(np.round(reference * 32767).astype("<i2").tobytes())
            capture = np.zeros((64000, 16))
            mono = np.repeat(envelope, 320) * np.sin(2 * np.pi * 400 * np.arange(32000) / 16000)
            capture[10240:10240 + len(mono)] = mono[:, None] * .4
            raw = root / "raw.wav"
            with wave.open(str(raw), "wb") as wav:
                wav.setparams((16, 4, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(np.round(capture * (2 ** 31 - 1)).astype("<i4").tobytes())
            result = gt.estimate_turn(raw, track, {"start": 0, "end": 2}, .6)
            self.assertTrue(result["accepted"])
            self.assertAlmostEqual(result["start"], .64)
            self.assertAlmostEqual(result["end"], 2.64)
            with wave.open(str(raw), "wb") as wav:
                wav.setparams((16, 4, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(bytes(64000 * 16 * 4))
            self.assertFalse(gt.estimate_turn(raw, track, {"start": 0, "end": 2}, .6)["accepted"])

    @unittest.skipUnless((c.ASSETS / "4385388.nlp").exists(), "source annotation not downloaded")
    def test_export_keeps_correct_output_number_text_and_uncertain_turns(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            plan = c.make_plan(c.load_turns(c.ASSETS / "4385388.rttm", c.ASSETS / "4385388.nlp"), "qa20")
            plan["sources"] = {kind: {"path": str(c.ASSETS / name), "sha256": c.digest(c.ASSETS / name)}
                               for kind, name in [("rttm", "4385388.rttm"), ("transcript", "4385388.nlp")]}
            c.dump(root / "run.json", {"stages": {}})
            c.dump(root / "session.json", plan)
            c.dump(root / "speaker_outputs.json", {"outputs": [
                {"output": n, "usb_port": f"confirmed-port-{n}"} for n in range(1, 11)]})
            (root / "ATTRIBUTION.txt").write_text("Test attribution")
            output = gt.export(root)
            rows = [json.loads(s) for s in (output / "utterances.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 19)
            self.assertEqual({r["output_speaker_number"] for r in rows}, set(range(1, 11)))
            self.assertEqual(sum(r["clean_reference"] for r in rows), 15)
            for row, event in zip(rows, plan["events"]):
                self.assertEqual(row["text"], event["text"])
                self.assertEqual(row["output_speaker_number"], event["output"])
                self.assertEqual(row["usb_port"], f"confirmed-port-{event['output']}")
            self.assertFalse((output / "utterances_recording_estimated.jsonl").exists())
            plan["events"][0]["text"] = "fabricated question"
            c.dump(root / "session.json", plan)
            with self.assertRaisesRegex(ValueError, "differs from source"):
                gt.export(root)


if __name__ == "__main__":
    unittest.main()
