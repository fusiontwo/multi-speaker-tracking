"""Offline tests for timing, microphone identity and manifest preparation."""

import io
import pickle
import runpy
import sys
import tempfile
import unittest
import zipfile
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import yaml

OWN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OWN_ROOT))

from src.dataloaders.ami import AMIDataset, collate_ami, create_dataloader, load_ami_config, prepare_ami
from src.dataloaders.ami.manifest import (
    AlignmentItem, RecordingSet, SupervisionSegment, SupervisionSet,
    fix_manifests, validate_recordings_and_supervisions,
)
from src.dataloaders.ami.prepare import (
    normalize_text_ami, parse_ami_annotations, resumable_download, split_segment,
)
from src.dataloaders.ami.splits import PARTITIONS


class AMITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.corpus = self.root / "corpus"
        self.audio_dir = self.corpus / "ES2004a/audio"
        self.audio_dir.mkdir(parents=True)
        self.annotation_dir = self.corpus / "ami_public_manual_1.6.2"
        for name in ("corpusResources", "segments", "words"):
            (self.annotation_dir / name).mkdir(parents=True)
        self.output = self.root / "manifests"
        # Signals differ by physical channel and time. PCM16 has exact comparisons.
        self.signal = ((np.arange(40000) % 1000) - 500).astype(np.int16)
        for channel in range(1, 9):
            self.write_channel(channel)
        (self.annotation_dir / "corpusResources/meetings.xml").write_text('''<meetings>
            <meeting observation="ES2004a">
              <speaker nxt_agent="A" global_name="FTEST001" channel="2"/>
              <speaker nxt_agent="B" global_name="MTEST002" channel="0"/>
            </meeting></meetings>''')
        for speaker, start, end, words in (
            ("A", .5, 2.2, '<w starttime="0.5" endtime="1.2">hello</w><w starttime="1.2" endtime="2.2">there</w><w starttime="2.2" endtime="2.2" punc="true">.</w>'),
            ("B", .75, 1.75, '<w starttime="0.75" endtime="1.75">yes</w>'),
        ):
            (self.annotation_dir / f"segments/ES2004a.{speaker}.segments.xml").write_text(
                f'<root><segment transcriber_start="{start}" transcriber_end="{end}"/></root>'
            )
            (self.annotation_dir / f"words/ES2004a.{speaker}.words.xml").write_text(f"<root>{words}</root>")

    def write_channel(self, channel, *, array="Array1", length=40000, sample_rate=16000):
        path = self.audio_dir / f"ES2004a.{array}-{channel:02d}.wav"
        sf.write(path, self.signal[:length] + channel * 1000, sample_rate, subtype="PCM_16")
        return path

    def prepare(self, **kwargs):
        return prepare_ami(self.corpus, self.annotation_dir, self.output, **kwargs)

    def dataset(self, **kwargs):
        return AMIDataset(self.output, chunk_duration=1.0, **kwargs)

    def test_split_and_roundtrip_preserve_physical_channels(self):
        result = self.prepare()
        self.assertEqual([len(result[s]["recordings"]) for s in ("train", "dev", "test")], [0, 0, 1])
        recording = result["test"]["recordings"]["ES2004a"]
        self.assertEqual(recording.channel_ids, list(range(8)))
        self.assertEqual(recording.num_samples, 40000)
        saved = RecordingSet.from_file(self.output / "ami-mdm_recordings_test.jsonl.gz")
        self.assertEqual(saved["ES2004a"].to_dict(), recording.to_dict())
        supervisions = SupervisionSet.from_file(self.output / "ami-mdm_supervisions_test.jsonl.gz")
        self.assertEqual({s.speaker for s in supervisions}, {"FTEST001", "MTEST002"})
        self.assertTrue(all(s.channel == list(range(8)) for s in supervisions))
        validate_recordings_and_supervisions(saved, supervisions, check_audio=True)
        self.assertEqual(len(RecordingSet.from_file(self.output / "ami-mdm_recordings_train.jsonl.gz")), 0)

    def test_exact_audio_and_overlap_clipping(self):
        self.prepare()
        dataset = self.dataset()
        self.assertEqual(len(dataset), 3)
        sample = dataset[1]
        self.assertEqual(sample["audio"].shape, (8, 16000))
        for ch in range(8):
            expected = (self.signal[16000:32000].astype(np.float32) + (ch + 1) * 1000) / 32768
            np.testing.assert_array_equal(sample["audio"][ch].numpy(), expected)
        labels = {s["speaker"]: s for s in sample["segments"]}
        self.assertEqual(set(labels), {"FTEST001", "MTEST002"})
        self.assertEqual((labels["FTEST001"]["start"], labels["FTEST001"]["end"]), (0, 1))
        self.assertEqual((labels["MTEST002"]["start"], labels["MTEST002"]["end"]), (0, .75))
        self.assertAlmostEqual(labels["FTEST001"]["words"][0]["end"], .2)
        self.assertIsNone(sample["sources"])
        self.assertEqual(sample["start_sample"], 16000)

    def test_padding_and_last_window(self):
        self.prepare()
        dataset = self.dataset()
        batch = collate_ami([dataset[0], dataset[-1]])
        self.assertEqual(batch["audio"].shape, (2, 8, 16000))
        self.assertEqual(batch["num_samples"].tolist(), [16000, 8000])
        self.assertEqual(batch["audio_mask"].sum(dim=1).tolist(), [16000, 8000])
        self.assertTrue(torch.equal(batch["audio"][1, :, 8000:], torch.zeros(8, 8000)))
        self.assertEqual(len(self.dataset(drop_last=True)), 2)
        self.assertEqual(len(self.dataset(chunk_shift=.5)), 4)

    def test_missing_channel_is_error_before_writing(self):
        (self.audio_dir / "ES2004a.Array1-03.wav").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Array1-03"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_different_lengths_and_rates_are_errors(self):
        self.write_channel(8, length=39999)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.prepare()
        self.write_channel(8, sample_rate=8000)
        with self.assertRaisesRegex(ValueError, "16000"):
            self.prepare()

    def test_array2_and_selected_channels_keep_physical_ids(self):
        for ch in range(1, 9):
            self.write_channel(ch, array="Array2")
        self.prepare(arrays=["Array2"], channels=[8, 2])
        sample = self.dataset()[0]
        self.assertEqual(sample["channel_ids"], [9, 15])
        self.assertEqual(sample["channel_names"], ["Array2-02", "Array2-08"])
        self.assertEqual(sample["audio"].shape, (2, 16000))

    def test_both_arrays(self):
        for ch in range(1, 9):
            self.write_channel(ch, array="Array2")
        self.prepare(arrays=["Array1", "Array2"])
        self.assertEqual(self.dataset()[0]["audio"].shape, (16, 16000))

    def test_zip_annotations_match_directory(self):
        archive = self.root / "annotations.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            for path in self.annotation_dir.rglob("*.xml"):
                zipped.write(path, "nested/" + path.relative_to(self.annotation_dir).as_posix())
        self.assertEqual(parse_ami_annotations(archive), parse_ami_annotations(self.annotation_dir))
        self.assertFalse((self.root / "nested").exists())

    def test_no_waveform_read_at_construction_and_picklable(self):
        self.prepare()
        with patch("src.dataloaders.ami.dataset.sf.SoundFile", side_effect=AssertionError("eager audio read")):
            dataset = self.dataset()
        restored = pickle.loads(pickle.dumps(dataset))
        torch.testing.assert_close(restored[0]["audio"], dataset[0]["audio"], rtol=0, atol=0)

    def test_changed_audio_detected_after_preparation(self):
        self.prepare()
        dataset = self.dataset()
        self.write_channel(1, length=39999)
        with self.assertRaisesRegex(ValueError, "changed"):
            dataset[0]

    def test_empty_training_split_is_not_reassigned(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "No recordings in split 'train'"):
            self.dataset(split="train")

    def test_config_paths_and_preparation_are_independent_of_cwd(self):
        config_dir = self.root / "configs"
        config_dir.mkdir()
        config_path = config_dir / "ami.yaml"
        config_path.write_text(yaml.safe_dump({
            "data": {"data_dir": "../corpus", "manifest_dir": "../manifests", "mic": "mdm"},
            "dataset": {"chunk_duration": 1.0},
            "loader": {"batch_size": 2, "num_workers": 0, "shuffle": False},
        }))
        config = load_ami_config(config_path)
        self.assertEqual(config["data"]["data_dir"], str(self.corpus))
        main = runpy.run_path(str(OWN_ROOT / "scripts/prepare_data.py"))["main"]
        with chdir(self.root):
            main(config_path)
        recordings = RecordingSet.from_file(self.output / "ami-mdm_recordings_test.jsonl.gz")
        self.assertEqual(len(recordings), 1)
        self.assertEqual(recordings["ES2004a"].num_samples, 40000)
        self.assertEqual(next(iter(create_dataloader(config_path)))["audio"].shape, (2, 8, 16000))
        self.assertEqual(AMIDataset.from_config(config_path)[0]["sample_rate"], 16000)

    def test_partition_ids_do_not_leak(self):
        for partition in PARTITIONS.values():
            train, dev, test = [set(partition[k]) for k in ("train", "dev", "test")]
            self.assertFalse(train & dev or train & test or dev & test)

    def test_text_normalization_and_segmentation(self):
        self.assertEqual(normalize_text_ami("Mm-Hmm, uh-huh O_K!", "kaldi"), "MM-HMM UH-HUH OK")
        self.assertEqual(normalize_text_ami("Hello!", "none"), "Hello!")
        words = [(0, .1, "one"), (.1, .2, "two"), (.2, .3, "three"), (.3, .3, ".")]
        self.assertEqual([len(g) for g in split_segment(words, 2)], [2, 1])
        labels = parse_ami_annotations(self.annotation_dir, normalize="none", keep_punctuation=True)
        first = labels[("ES2004a", "FTEST001", 2)][0]
        self.assertEqual(first.text, "hello there.")
        self.assertEqual(first.words[-1].duration, 0)

    def test_clip_annotations_outside_audio(self):
        recordings = self.prepare()["test"]["recordings"]
        segment = SupervisionSegment("boundary", "ES2004a", -.5, 4., list(range(8)), "speaker",
                                     alignment={"word": [AlignmentItem(-.5, 4., "word")]})
        recordings, labels = fix_manifests(recordings, SupervisionSet([segment]))
        self.assertEqual(labels["boundary"].start, 0)
        self.assertEqual(labels["boundary"].duration, 2.5)
        self.assertEqual(labels["boundary"].alignment["word"][0].duration, 2.5)
        validate_recordings_and_supervisions(recordings, labels)

    def test_unknown_or_missing_requested_meeting(self):
        with self.assertRaisesRegex(FileNotFoundError, "ES2002a"):
            self.prepare(meeting_ids=["ES2002a"])
        with self.assertRaisesRegex(ValueError, "channels"):
            self.prepare(channels=[1, 1])

    def test_incompatible_batch_rejected(self):
        self.prepare()
        first, second = self.dataset()[0], self.dataset()[1]
        second["channel_names"] = list(reversed(second["channel_names"]))
        with self.assertRaisesRegex(ValueError, "layout"):
            collate_ami([first, second])

    def test_sdm_and_ihm_modes(self):
        self.prepare(mic="sdm")
        self.assertEqual(self.dataset(mic="sdm")[0]["audio"].shape, (1, 16000))
        for ch in range(4):
            sf.write(self.audio_dir / f"ES2004a.Headset-{ch}.wav", self.signal, 16000, subtype="PCM_16")
        self.prepare(mic="ihm")
        labels = SupervisionSet.from_file(self.output / "ami-ihm_supervisions_test.jsonl.gz")
        self.assertEqual({s.speaker: s.channel for s in labels}, {"FTEST001": [2], "MTEST002": [0]})

    def test_resumable_download_ignoring_range_restarts(self):
        destination = self.root / "download.wav"
        destination.with_name("download.wav.part").write_bytes(b"old")
        response = io.BytesIO(b"complete")
        response.status = 200
        response.headers = {"Content-Length": "8"}
        with patch("urllib.request.urlopen", return_value=response):
            resumable_download("https://example.invalid/test", destination)
        self.assertEqual(destination.read_bytes(), b"complete")
        self.assertFalse(destination.with_name("download.wav.part").exists())


if __name__ == "__main__":
    unittest.main()
