"""Offline CPU smoke tests using the installed checkpoints and small local audio fixtures."""
import csv
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from research_baseline.diarization_benchmark import rttm_turns

BASE = Path(__file__).resolve().parents[2]
ART = BASE / ".artifacts"
SPREAD = Path(__file__).with_name("uma16_spread8.json")
CHANNELS = json.loads(SPREAD.read_text())["uma16_channels"]


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", *args])


class InferenceSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        cls.raw = cls.work / "meeting.wav"
        clip = ART / "src/diarizen/example/EN2002a_30s.wav"
        # Only hardware channel 7 carries speech. An off-by-one selection gives silence.
        ffmpeg("-i", clip, "-t", "3.06", "-af", "pan=16c|c7=c0", "-c:a", "pcm_s32le", cls.raw)

    def infer(self, model, audio, out, *options, error=None):
        args = [sys.executable, "-B", "-m", "research_baseline.inference", model, audio, out, *map(str, options)]
        run = subprocess.run(args, cwd=BASE, capture_output=True, text=True)
        if error is None:
            self.assertEqual(run.returncode, 0, run.stderr[-3000:])
            self.assertTrue(out.is_file())
        else:
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(error, run.stderr)

    def test_diarizers(self):
        cases = [(name, []) for name in ("community", "diarizen", "diarizen-v2", "nemotron")]
        cases += [("nemotron", ["--latency", latency]) for latency in ("1.04", "0.64", "0.32")]
        for model, options in cases:
            with self.subTest(model=model, options=options):
                out = self.work / ("-".join([model, *options]) + ".rttm")
                self.infer(model, self.raw, out, "--uma16-channels", 7, *options)
                turns = rttm_turns(out)
                self.assertEqual(set(turns), {"meeting"})
                for a, b, speaker in turns["meeting"]:
                    # Native diarizer boundaries include their final padded frame.
                    self.assertTrue(0 <= a < 3.06 and a < b and math.isfinite(b) and speaker)

    def test_lseend(self):
        raw = self.work / "IS1009a.wav"
        ihm = ART / "data/ami/ihm/IS1009a.Mix-Headset.wav"
        ffmpeg("-i", ihm, "-t", "60", "-af", "pan=16c|c15=c0", "-c:a", "pcm_s32le", raw)
        out = self.work / "ls.rttm"
        self.infer("lseend", raw, out, "--uma16-channels", 15)
        turns = rttm_turns(out)["IS1009a"]
        # The first complete turn is also present in the archived full-meeting RTTM.
        archived = ART / "outputs/research-lseend-rttm-ami-ihm/IS1009a.rttm"
        self.assertIn(rttm_turns(archived)["IS1009a"][0], turns)

    def test_lseend_oracle_segments(self):
        segments = self.work / "segments"
        segments.write_text("utt0 meeting 0.041 0.260\nother other-recording 0 1\n")
        out = self.work / "ls-oracle.rttm"
        self.infer("lseend", self.raw, out, "--uma16-channels", 7, "--max-speakers", 5,
                   "--frontend", "kaldi-file", "--oracle-sad-segments", segments)
        active = set()
        for line in out.read_text().splitlines():
            fields = line.split()
            start, duration = (round(10 * float(v)) for v in fields[3:5])
            active.update(range(start, start + duration))
        self.assertEqual(active, {1, 2})

    def test_phasecoder(self):
        out = self.work / "azimuth.csv"
        self.infer("phasecoder", self.raw, out, "--uma16-channels", *CHANNELS, "--geometry", SPREAD)
        with out.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 12)  # drop final 60 ms
        self.assertEqual(float(rows[0]["gain_db"]), 0)
        for i, row in enumerate(rows):
            label = int(row["class"])
            self.assertIn(label, range(38))
            self.assertEqual((float(row["start_s"]), float(row["end_s"])), (i * .25, (i + 1) * .25))
            self.assertTrue(-20 <= float(row["gain_db"]) <= 20)
            if label == 37:
                self.assertEqual(row["azimuth_deg"], "")
            else:
                self.assertEqual(float(row["azimuth_deg"]), -180 + 10 * label)

    def test_spatex(self):
        archive = ART / "outputs/spatex-research-20261130"
        case = json.loads((archive / "interface.json").read_text())
        scene = Path(case["scene"])
        audio = ART / "outputs/spatex-trackb-20261130/Testset/seg_2s" / scene.parent / "mixture" / (scene.name + ".wav")
        out = self.work / "target.wav"
        self.infer("spatex", audio, out, "--azimuth", case["azimuth_deg"], "--geometry", archive / "interface/geometry.json")
        def pcm(path):
            return ffmpeg("-i", path, "-f", "f32le", "-")
        self.assertEqual(pcm(out), pcm(archive / "interface/cli_output.wav"))

    def test_contract_errors(self):
        out = self.work / "rejected"
        for name in ("dicow", "dixtral", "official"):
            self.infer(name, self.raw, out, error="invalid choice")
        self.infer("community", self.raw, out, error="channel count")
        self.infer("community", self.raw, out, "--uma16-channels", 16, error="between 0 and 15")
        self.infer("spatex", self.raw, out, "--geometry", SPREAD, error="--azimuth")
        self.infer("spatex", self.raw, out, "--geometry", SPREAD, "--azimuth", 0, error="8000 Hz")
        self.infer("phasecoder", self.raw, out, "--uma16-channels", *reversed(CHANNELS),
                   "--geometry", SPREAD, error="order differs")
        wrong = self.work / "bad.json"
        wrong.write_text('{"mic_xyz":[[0,0,0]]}')
        self.infer("phasecoder", self.raw, out, "--uma16-channels", *CHANNELS, "--geometry", wrong,
                   error="one finite XYZ row")
        self.assertFalse(out.exists())
        out.write_text("existing result")
        self.infer("community", self.raw, out, "--uma16-channels", 7, error="already exists")
        self.assertEqual(out.read_text(), "existing result")

    def test_invalid_wave_header(self):
        wav = self.work / "truncated-header.wav"
        wav.write_bytes(b"RIFF")
        out = self.work / "rejected-header.rttm"
        self.infer("community", wav, out, error="cannot read input WAV")
        self.assertFalse(out.exists())

    def test_nonfinite_float_wav(self):
        def make_wav(stem, channels, rate, bits, index, value):
            encoding = f"f{bits}le"
            frame = bytearray(channels * (bits // 8))
            struct.pack_into("<f" if bits == 32 else "<d", frame, index * (bits // 8), value)
            path = self.work / (stem + ".wav")
            # Place the invalid frame beyond the first read block.
            pcm = bytes(len(frame) * 8201) + frame
            subprocess.run(["ffmpeg", "-v", "error", "-f", encoding, "-ar", str(rate), "-ac",
                            str(channels), "-i", "-", "-c:a", "pcm_" + encoding, path], input=pcm, check=True)
            return path

        mono = make_wav("bad-f64", 1, 16000, 64, 0, float("nan"))
        raw = make_wav("bad-uma", 16, 16000, 32, 4, float("inf"))
        sad = self.work / "blank.rttm"
        sad.write_text("")
        out = self.work / "float-contract.json"
        options = ("--activity-rttm", sad, "--conditioning", "estimated")
        self.infer("dicow", mono, out, *options, error="non-finite samples")
        self.infer("dicow", raw, out, "--uma16-channels", 4, *options, error="non-finite samples")
        self.assertFalse(out.exists())
        self.infer("dicow", raw, out, "--uma16-channels", 0, *options)
        self.assertTrue(out.is_file())

    def test_activity_outside_recording(self):
        mono = self.work / "activity-interval.wav"
        ffmpeg("-i", self.raw, "-af", "pan=1c|c0=c7", mono)
        activity = self.work / "activity-interval.rttm"
        activity.write_text("SPEAKER activity-interval 1 4.0 1.0 <NA> <NA> target <NA> <NA>\n")
        for model in ("dicow", "dixtral"):
            with self.subTest(model=model):
                dest = self.work / f"invalid-interval-{model}.json"
                self.infer(model, mono, dest, "--activity-rttm", activity, "--conditioning", "estimated",
                           error="outside the recording")
                self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
