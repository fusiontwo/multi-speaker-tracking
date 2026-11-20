"""Offline checks of the automatic gate and detection of replayed speech."""
import copy
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

import conference as c
import record_conference as r


def valid_metadata():
    return dict(status="stopped", error=None, active_channels=list(range(1, 17)), muted_channels=[],
                channels=16, sample_format="S32_LE", duration_seconds=65, frames=65 * 16000,
                verification={"all_saved_channels_bit_exact": True},
                files={"channels": [f"channel{i}.wav" for i in range(1, 17)]},
                levels=[dict(channel=i, rms_dbfs=-40, loudest_100ms_rms_dbfs=-30, near_clipped_samples=0)
                        for i in range(1, 17)])


class RecordingTests(unittest.TestCase):
    def test_gate_rejects_failed_incomplete_silent_clipped_or_muted_recordings(self):
        meta = valid_metadata()
        self.assertTrue(r.quality_gate(meta, 60)["passed"])
        variants = []
        for update in [dict(status="error"), dict(duration_seconds=59), dict(muted_channels=[1]),
                       dict(active_channels=[3, 5, 12, 14]), dict(verification={})]:
            changed = copy.deepcopy(meta)
            changed.update(update)
            variants.append(changed)
        changed = copy.deepcopy(meta)
        changed["levels"][15]["rms_dbfs"] = None
        variants.append(changed)
        changed = copy.deepcopy(meta)
        changed["levels"][0]["near_clipped_samples"] = 10000
        variants.append(changed)
        for changed in variants:
            self.assertFalse(r.quality_gate(changed, 60)["passed"])

    def test_receipt_check_finds_delay_in_all_sixteen_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            envelope = np.random.default_rng(7).uniform(.02, .2, 100)
            ref = np.repeat(envelope, 960) * np.sin(2 * np.pi * 400 * np.arange(96000) / 48000)
            path = folder / "reference.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
                wav.writeframes(np.round(ref * 32767).astype("<i2").tobytes())
            capture = np.zeros((4 * 16000, 16), dtype=np.float64)
            delay = round(.64 * 16000)
            mono = np.repeat(envelope, 320) * np.sin(2 * np.pi * 400 * np.arange(32000) / 16000)
            capture[delay:delay + len(mono)] = mono[:, None] * np.linspace(.2, .5, 16)[None, :]
            raw = folder / "capture.wav"
            with wave.open(str(raw), "wb") as wav:
                wav.setparams((16, 4, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(np.round(capture * (2 ** 31 - 1)).astype("<i4").tobytes())
            result = r.speech_alignment(raw, {1: path}, seconds=2)
            self.assertTrue(result["passed"])
            self.assertAlmostEqual(result["coarse_lag_seconds"], .64)
            self.assertGreater(result["minimum_correlation"], .99)
            # Muting one microphone must fail even when the other 15 match.
            capture[:, 15] = 0
            with wave.open(str(raw), "wb") as wav:
                wav.setparams((16, 4, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(np.round(capture * (2 ** 31 - 1)).astype("<i4").tobytes())
            self.assertFalse(r.speech_alignment(raw, {1: path}, seconds=2)["passed"])

    @unittest.skipUnless((c.ASSETS / "4385388.rttm").exists(), "download the pinned source annotations first")
    def test_curated_session_includes_all_eight_complete_first_answers(self):
        turns = c.load_turns(c.ASSETS / "4385388.rttm", c.ASSETS / "4385388.nlp")
        plan = c.make_plan(turns, "qa20")
        self.assertGreaterEqual(plan["duration"], 1200)
        self.assertEqual([e["turn_id"] for e in plan["events"]], list(c.QA20_TURNS))
        self.assertEqual({e["output"] for e in plan["events"]}, set(range(1, 11)))
        for event in plan["events"]:
            source = next(t for t in turns if t["id"] == event["turn_id"])
            self.assertEqual(event["text"], source["text"])
            self.assertAlmostEqual(event["end"] - event["start"], source["clip_end"] - source["clip_start"], places=4)

    @unittest.skipUnless((c.ASSETS / "4385388.rttm").exists(), "pinned source required")
    def test_interactive_timing_preserves_words_and_has_six_two_speaker_overlaps(self):
        turns = c.load_turns(c.ASSETS / "4385388.rttm", c.ASSETS / "4385388.nlp")
        original = c.make_plan(turns, "qa20")
        plan = c.make_plan(turns, "qa20_interactive")
        self.assertGreaterEqual(plan["duration"], 1200)
        overlaps = []
        for a, b in zip(plan["events"], plan["events"][1:]):
            gap = b["start"] - a["end"]
            if gap < 0:
                self.assertNotEqual(a["output"], b["output"])
                self.assertAlmostEqual(gap, -.4)
                overlaps.append((a, b))
            else:
                self.assertAlmostEqual(gap, .15)
        self.assertEqual(len(overlaps), 6)
        for a, b in zip(original["events"], plan["events"]):
            self.assertEqual(a["text"], b["text"])
            self.assertEqual(a["source_start_frame"], b["source_start_frame"])
            self.assertEqual(a["end_frame"] - a["start_frame"], b["end_frame"] - b["start_frame"])

    @unittest.skipUnless((c.ROOT / "sessions/yeti_qa20/session.json").exists(), "prepared session required")
    def test_probe_exercises_all_outputs_and_clips_match_source_samples(self):
        plan, files = c.load_session(c.ROOT / "sessions/yeti_qa20")
        with tempfile.TemporaryDirectory() as directory:
            probe, tracks = r.build_probe(plan, files, Path(directory) / "probe")
            clips = c.prepare_turn_clips(probe, tracks, directory)
            self.assertEqual(probe["duration"], 60)
            self.assertEqual({e["output"] for e in probe["events"]}, set(range(1, 11)))
            self.assertLess(probe["events"][1]["start"], probe["events"][0]["end"])
            for event, clip in zip(probe["events"], clips):
                original = next(e for e in plan["events"] if e["output"] == event["output"])
                with wave.open(str(files[event["output"]]), "rb") as wav:
                    wav.setpos(original["start_frame"] + c.RATE)
                    expected = wav.readframes(4 * c.RATE)
                with wave.open(str(clip), "rb") as wav:
                    self.assertEqual(wav.getnframes(), 4 * c.RATE)
                    self.assertEqual(wav.readframes(wav.getnframes()), expected)


if __name__ == "__main__":
    unittest.main()
