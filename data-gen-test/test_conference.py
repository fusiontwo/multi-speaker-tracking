"""Routing, semantic order, port identity, and failure cleanup; no audible output."""
import argparse
from contextlib import redirect_stdout
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

import conference as c


def fixture_turns():
    sequence = ["0", "1", "2", "3", "0"]
    for i, sid in enumerate(s for s in c.CAST if c.CAST[s][1] == "audience"):
        sequence += [sid, str(2 + i % 2), "0"]
    sequence += ["2"]
    return [dict(id=i, speaker=sid, start=i * .12, end=i * .12 + .06,
                 clip_start=i * .12, clip_end=i * .12 + .06, text=f"turn {i}")
            for i, sid in enumerate(sequence)]


def sink(number):
    return dict(name=f"sink-{number}", port=f"usb-{number}", properties={"alsa.card": str(number)})


class TimelineTests(unittest.TestCase):
    def test_dialogue_order_and_voice_identity_are_preserved(self):
        turns = fixture_turns()
        plan = c.make_plan(turns)
        events = plan["events"]
        expected = [t["id"] for t in turns if t["id"] >= 5 and t["speaker"] in c.CAST]
        self.assertEqual([e["turn_id"] for e in events], expected)
        self.assertEqual({e["output"] for e in events}, set(range(1, 11)))
        self.assertEqual(events[0]["start_frame"], 3 * c.RATE)
        self.assertTrue(all(a["end_frame"] <= b["start_frame"] for a, b in zip(events, events[1:])))
        for event in events:
            self.assertEqual(event["output"], c.CAST[event["speaker_id"]][0])
            self.assertEqual(event["end_frame"] - event["start_frame"],
                             event["source_end_frame"] - event["source_start_frame"])
        # Operator removed between question blocks; the actual question/answer
        # timing is unchanged while the edit receives a deliberate short pause.
        self.assertAlmostEqual(events[1]["start"] - events[0]["end"], .06)
        self.assertAlmostEqual(events[2]["start"] - events[1]["end"], .7)
        full = c.make_plan(turns, "full")
        self.assertEqual([e["speaker_id"] for e in full["events"][:2]], ["2", "3"])

    def test_missing_audience_is_not_replaced_by_another_voice(self):
        with self.assertRaisesRegex(ValueError, "8명"):
            c.make_plan([t for t in fixture_turns() if t["speaker"] != "12"])

    def test_rttm_join_and_boundary_context(self):
        with tempfile.TemporaryDirectory() as directory:
            rttm, nlp = Path(directory) / "x.rttm", Path(directory) / "x.nlp"
            rttm.write_text(f"SPEAKER {c.FILE_ID} 1 0.2 0.3 <NA> <NA> 2 <NA> <NA>\n"
                            f"SPEAKER {c.FILE_ID} 1 0.8 0.2 <NA> <NA> 2 <NA> <NA>\n"
                            f"SPEAKER {c.FILE_ID} 1 1.02 0.4 <NA> <NA> 3 <NA> <NA>\n")
            nlp.write_text("token|speaker|punctuation\nHello|2|.\nYes|3|.\n")
            turns = c.load_turns(rttm, nlp)
            self.assertEqual(len(turns), 2)
            self.assertEqual(turns[0]["end"], 1.0)
            self.assertAlmostEqual(turns[0]["clip_end"], turns[1]["clip_start"])
            nlp.write_text("token|speaker|punctuation\nHello|3|.\nYes|2|.\n")
            with self.assertRaisesRegex(ValueError, "순서"):
                c.load_turns(rttm, nlp)

    def test_overlapping_reference_is_rejected_for_mixed_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            rttm, nlp = Path(directory) / "x.rttm", Path(directory) / "x.nlp"
            rttm.write_text(f"SPEAKER {c.FILE_ID} 1 0.2 1.0 <NA> <NA> 2 <NA> <NA>\n"
                            f"SPEAKER {c.FILE_ID} 1 1.0 1.0 <NA> <NA> 3 <NA> <NA>\n")
            with self.assertRaisesRegex(ValueError, "겹치는"):
                c.load_turns(rttm, nlp)


class RenderTests(unittest.TestCase):
    def test_actual_wav_samples_go_to_only_the_assigned_speaker(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = root / "source.wav"
            turns = fixture_turns()
            length = round((turns[-1]["end"] + .1) * c.RATE)
            signal = np.full(length, 6000, dtype="<i2")
            with wave.open(str(source), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(c.RATE)
                wav.writeframes(signal.tobytes())
            plan = c.make_plan(turns)
            output = root / "rendered"
            c.render(plan, source, output, normalize=False)
            loaded, files = c.load_session(output)
            self.assertEqual(loaded["events"], plan["events"])
            for number, path in files.items():
                with wave.open(str(path), "rb") as wav:
                    self.assertEqual(wav.getnframes(), plan["total_frames"])
                    self.assertEqual(wav.readframes(100), b"\0" * 200)
                    for event in plan["events"]:
                        wav.setpos((event["start_frame"] + event["end_frame"]) // 2)
                        actual = int(np.frombuffer(wav.readframes(1), dtype="<i2")[0])
                        self.assertEqual(actual, 6000 if number == event["output"] else 0)
            # Playback must reject an accidentally edited track.
            with files[1].open("r+b") as stream:
                stream.seek(44)
                stream.write(b"\x01\x00")
            with self.assertRaisesRegex(ValueError, "내용"):
                c.load_session(output)

    def test_sparse_header_size_and_silence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "silence.wav"
            c.create_sparse_wav(path, 12345)
            with wave.open(str(path)) as wav:
                self.assertEqual(wav.getnframes(), 12345)
                self.assertEqual(wav.readframes(12345), b"\0" * 24690)
            with self.assertRaises(FileExistsError):
                c.create_sparse_wav(path, 10)


class DeviceTests(unittest.TestCase):
    def test_usb_ports_remain_fixed_after_sink_names_change(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory) / "map.json"
            original = [sink(i) for i in range(1, 11)]
            c.bind_outputs(path, original)
            current = [dict(s, name=s["name"] + "-renamed") for s in reversed(original)]
            self.assertEqual(c.resolve_outputs(path, current)[1]["name"], "sink-1-renamed")
            with self.assertRaisesRegex(ValueError, "ありません|없습니다"):
                c.resolve_outputs(path, current[:-1])
            with self.assertRaises(FileExistsError):
                c.bind_outputs(path, original)
            data = json.loads(path.read_text())
            data["outputs"][1]["usb_port"] = data["outputs"][0]["usb_port"]
            c.dump(path, data)
            with self.assertRaisesRegex(ValueError, "중복"):
                c.resolve_outputs(path, current)

    def test_partial_launch_failure_stops_already_running_children(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            plan = c.make_plan(fixture_turns())
            child = Mock(pid=1234)
            child.poll.return_value = None
            args = argparse.Namespace(map="unused", check=False, speaker_volume=None,
                                      volume=70, countdown=0, seconds=10)
            with patch.object(c, "require"), patch.object(c, "load_session", return_value=(
                    plan, {n: Path("fake.wav") for n in range(1, 11)})), \
                    patch.object(c, "discover_speakers", return_value=[]), \
                    patch.object(c, "resolve_outputs", return_value={n: sink(n) for n in range(1, 11)}), \
                    patch.object(c.subprocess, "run"), \
                    patch.object(c, "prepare_turn_clips", return_value=[Path("fake.wav")] * len(plan["events"])), \
                    patch.object(c.time, "sleep"), \
                    patch.object(c.time, "monotonic", side_effect=itertools.count(0, .1)), \
                    patch.object(c.subprocess, "Popen", side_effect=[child, OSError("USB gone")]):
                with self.assertRaises(OSError):
                    c.play_session(directory, args)
            child.terminate.assert_called_once()
            child.wait.assert_called_once()
            rows = [json.loads(line) for p in Path(directory).glob("playback_*.jsonl")
                    for line in p.read_text().splitlines()]
            self.assertEqual(rows[-1]["kind"], "error")

    def test_check_does_not_launch_audio_or_change_device_volume(self):
        plan = c.make_plan(fixture_turns())
        args = argparse.Namespace(map="unused", check=True, speaker_volume=100)
        with redirect_stdout(io.StringIO()), patch.object(c, "require"), \
                patch.object(c, "load_session", return_value=(plan, {})), \
                patch.object(c, "discover_speakers", return_value=[]), \
                patch.object(c, "resolve_outputs", return_value={n: sink(n) for n in range(1, 11)}), \
                patch.object(c, "set_volumes") as volumes, patch.object(c.subprocess, "Popen") as popen:
            self.assertEqual(c.play_session("unused", args), 0)
            volumes.assert_not_called()
            popen.assert_not_called()

    def test_invalid_numbers(self):
        for value in ["nan", "inf", "-1", "101"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                c.bounded_float(0, 100)(value)


if __name__ == "__main__":
    unittest.main()
