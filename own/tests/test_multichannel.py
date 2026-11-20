"""Offline fixtures covering release layouts, channel identity and safe downloads."""

import hashlib
import json
import shutil
import sys
import tempfile
import threading
import unittest
import zipfile
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

OWN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OWN_ROOT))

from src.dataloaders import libricss, notsofar, realman, mcorec
from src.dataloaders.common import load_config, recording, save_manifests
from src.dataloaders.multichannel import MultichannelDataset, collate_multichannel
from src.dataloaders.download import verify_file, extract_archive, check_space, safe_destination, download_http, download_huggingface


class MultichannelTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.signal = np.arange(6400, dtype=np.int16) - 3200

    def config(self, name):
        return {"name": name, "data": {"root": str(self.root), "raw_dir": str(self.raw),
                "manifest_dir": str(self.root / "manifests"), "splits": {"test": "test"}},
                "dataset": {"chunk_duration": .25}, "loader": {"batch_size": 2}}

    def wav(self, path, channels=1, rate=16000):
        path.parent.mkdir(parents=True, exist_ok=True)
        samples = np.stack([self.signal + 100 * c for c in range(channels)], axis=1)
        sf.write(path, samples, rate, subtype="PCM_16")
        return samples.astype(np.float32).T / 32768

    def test_interleaved_channels_clipping_padding_and_order(self):
        path = self.raw / "array.wav"
        expected = self.wav(path, 7)
        labels = [{"speaker": "a", "start": .1, "end": .35, "text": "a"},
                  {"speaker": "b", "start": .2, "end": .39, "text": "b"}]
        row = recording("meeting", [path], channel_ids=list(range(7)), segments=labels)
        config = self.config("libricss")
        save_manifests(config, {"test": [row]})
        ds = MultichannelDataset(config["data"]["manifest_dir"], chunk_duration=.25, channels=[6, 0, 3])
        self.assertEqual(len(ds), 2)
        np.testing.assert_array_equal(ds[0]["audio"].numpy(), expected[[6, 0, 3], :4000])
        self.assertEqual(ds[-1]["start_sample"], 4000)
        self.assertEqual({s["speaker"] for s in ds[-1]["segments"]}, {"a", "b"})
        self.assertAlmostEqual(ds[-1]["segments"][0]["end"], .1)
        batch = collate_multichannel([ds[0], ds[1]])
        self.assertEqual(tuple(batch["audio"].shape), (2, 3, 4000))
        self.assertEqual(batch["audio_mask"].sum(dim=1).tolist(), [4000, 2400])
        self.assertEqual(batch["audio"][1, :, 2400:].count_nonzero(), 0)
        with self.assertRaises(IndexError):
            ds[2]

    def test_libricss_keeps_session_zero_out_of_test(self):
        for session in (0, 1):
            meeting = self.raw / "OV20" / f"overlap_ratio_20.0_sil0.1_1.0_session{session}_actual20.0"
            self.wav(meeting / "record/raw_recording.wav", 7)
            labels = meeting / "transcription/meeting_info.txt"
            labels.parent.mkdir()
            labels.write_text("start_time\tend_time\tspeaker\tutterance_id\ttranscription\n"
                              "0.1\t0.3\t123\t123-1\thello world\n")
        config = self.config("libricss")
        config["data"]["require_complete"] = False
        summary = libricss.prepare(config)
        self.assertEqual([summary["splits"][s]["recordings"] for s in ("train", "dev", "test")], [0, 1, 1])
        ds = MultichannelDataset(config["data"]["manifest_dir"], "test", chunk_duration=.25)
        self.assertIn("session1", ds[0]["recording_id"])
        config["data"]["require_complete"] = True
        with self.assertRaisesRegex(ValueError, "Incomplete LibriCSS"):
            libricss.prepare(config)

    def test_notsofar_groups_mono_files_and_preserves_word_timing(self):
        meeting = self.raw / "test/MTG_1"
        for channel in range(7):
            self.wav(meeting / f"mc_device/ch{channel}.wav")
        (meeting / "gt_transcription.json").write_text(json.dumps([{
            "speaker_id": "speaker_a", "start_time": .1, "end_time": .35,
            "text": "hello", "word_timing": [["hello", .2, .35]]}]))
        config = self.config("notsofar")
        notsofar.prepare(config)
        ds = MultichannelDataset(config["data"]["manifest_dir"], chunk_duration=.25)
        word = ds[1]["segments"][0]["words"][0]
        self.assertEqual(word["start"], 0)
        self.assertAlmostEqual(word["end"], .1)
        (meeting / "mc_device/ch6.wav").unlink()
        with self.assertRaises(FileNotFoundError):
            notsofar.prepare(config)

    def test_realman_32_channels_native_rate_target_and_location(self):
        stem = "TEST_M_ROOM_P0001_P0001W0001"
        folder = self.raw / "test/ma_noisy_speech/Room/moving/P0001"
        for channel in range(32):
            self.wav(folder / f"{stem}_CH{channel}.flac", rate=48000)
        self.wav(self.raw / f"test/dp_speech/Room/moving/P0001/{stem}.flac", rate=48000)
        (self.raw / "test/test_moving_source_location.csv").write_text(
            f'filename,angle(°),distance,ele\ntest/ma_noisy_speech/Room/moving/P0001/{stem}.flac,"10,20","1,1",0\n')
        config = self.config("realman")
        realman.prepare(config)
        ds = MultichannelDataset(config["data"]["manifest_dir"], chunk_duration=.1)
        item = ds[0]
        self.assertEqual(item["sample_rate"], 48000)
        self.assertEqual(tuple(item["audio"].shape), (32, 4800))
        self.assertEqual(tuple(item["sources"].shape), (1, 4800))
        self.assertEqual(item["metadata"]["motion"], "moving")
        self.assertEqual(item["metadata"]["location"]["original"]["angle(°)"], "10,20")
        batch = collate_multichannel([ds[0], ds[1]])
        self.assertEqual(tuple(batch["sources"].shape), (2, 1, 4800))

    def test_mcorec_labels_and_conversation_groups(self):
        session = self.raw / "dev/session_1"
        self.wav(session / "central_audio.wav")
        labels = session / "labels"
        labels.mkdir()
        (labels / "spk_0.vtt").write_text("WEBVTT\n\n1\n00:00:00.100 --> 00:00:00.300 align:start\nHello\nthere\n")
        (labels / "speaker_to_cluster.json").write_text('{"spk_0": 1}')
        config = self.config("mcorec")
        config["data"]["splits"] = {"dev": "dev"}
        mcorec.prepare(config)
        ds = MultichannelDataset(config["data"]["manifest_dir"], "dev", chunk_duration=.25)
        self.assertEqual(ds[0]["segments"][0]["text"], "Hello there")
        self.assertEqual(ds[0]["metadata"]["conversation_groups"], {"spk_0": 1})
        self.assertEqual(ds[0]["audio"].shape[0], 1)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is needed for camera audio extraction")
    def test_camera_audio_selects_first_channel_without_averaging(self):
        source, output = self.raw / "source.wav", self.raw / "central_audio.wav"
        expected = self.wav(source, 2)
        mcorec.extract_audio(source, output)
        audio, rate = sf.read(output, dtype="float32")
        self.assertEqual(rate, 16000)
        np.testing.assert_array_equal(audio, expected[0])

    def test_native_rate_and_channel_length_mismatch_are_rejected(self):
        a, b = self.raw / "a.wav", self.raw / "b.wav"
        self.wav(a)
        self.wav(b, rate=48000)
        with self.assertRaisesRegex(ValueError, "Unsynchronized"):
            recording("r", [a, b], channel_ids=[0, 1])
        with self.assertRaisesRegex(ValueError, "channel count"):
            recording("r", [a], channel_ids=[0, 1])

    def test_config_paths_resolve_from_yaml(self):
        config = self.config("libricss")
        config["data"] = {"root": ".", "raw_dir": "raw", "manifest_dir": "manifests"}
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        self.assertEqual(load_config(path)["data"]["raw_dir"], str(self.raw))

    def test_checksum_detects_same_length_corruption(self):
        path = self.raw / "file"
        path.write_bytes(b"correct")
        entry = {"path": "file", "size": 7, "lfs": {"oid": hashlib.sha256(b"correct").hexdigest()}}
        self.assertTrue(verify_file(path, entry))
        path.write_bytes(b"CORRUPT")
        self.assertFalse(verify_file(path, entry))

    def test_zip_extraction_and_path_traversal(self):
        archive = self.root / "valid.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("dev/session/metadata.json", "{}")
        members = extract_archive(archive, self.raw, reserve_gib=0)
        self.assertEqual(members, [{"path": "dev/session/metadata.json", "size": 2}])
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("../escape", "bad")
        with self.assertRaises(ValueError):
            extract_archive(archive, self.raw, reserve_gib=0)
        self.assertFalse((self.root / "escape").exists())
        with self.assertRaises(ValueError):
            safe_destination(self.raw, "../../escape")

    def test_disk_guard_rejects_unavailable_capacity(self):
        with self.assertRaises(OSError):
            check_space(self.raw, 10 ** 30, reserve_gib=0)

    def test_plan_does_not_overwrite_a_blocked_download_status(self):
        config = self.config("mcorec")
        config["download"] = {"repo_id": "test/dataset", "revision": "pinned"}
        status = self.root / "download_status.json"
        status.write_text('{"status": "blocked_access"}')
        with patch("src.dataloaders.download.get_inventory", return_value=[{"path": "data.zip", "size": 10}]):
            report = download_huggingface(config, plan_only=True)
        self.assertEqual(report["selected_bytes"], 10)
        self.assertEqual(json.loads(status.read_text())["status"], "blocked_access")

    def test_http_resume_and_server_ignoring_range(self):
        content = b"immutable dataset payload"
        requests_seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requested = self.headers.get("Range")
                requests_seen.append(requested)
                start = int(requested.split("=")[1].split("-")[0]) if requested else 0
                if self.path == "/range" and requested:
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(content)-1}/{len(content)}")
                    payload = content[start:]
                else:
                    self.send_response(200)
                    payload = content
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        entry = {"path": "file", "size": len(content), "lfs": {"oid": hashlib.sha256(content).hexdigest()}}
        for behavior in ("range", "ignore"):
            path = self.raw / behavior
            path.with_name(path.name + ".part").write_bytes(content[:5])
            download_http(f"http://127.0.0.1:{server.server_port}/{behavior}", path, entry)
            self.assertEqual(path.read_bytes(), content)
        self.assertEqual(requests_seen, ["bytes=5-", "bytes=5-"])


if __name__ == "__main__":
    unittest.main()
