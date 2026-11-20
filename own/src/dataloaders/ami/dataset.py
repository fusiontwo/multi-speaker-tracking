"""Read meeting windows on demand. Waveforms are never preloaded in __init__."""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from .manifest import RecordingSet, SupervisionSet, validate_recordings_and_supervisions
from .prepare import load_ami_config
from .collate import collate_ami


class AMIDataset(Dataset):
    """One item is a window of synchronous microphone channels and speech labels.

    audio: float32 [C, T], with original amplitudes (no normalization/resampling).
    segments/words: times in seconds relative to this window, clipped to its bounds.
    start_sample: window origin on the original recording timeline.
    sources: None, since AMI array audio does not provide clean separation targets.

    Channel order is physical array/channel order, independent of config list order.
    Windows are ordered by meeting ID and time; keep shuffle=False for tracking.
    """

    def __init__(
        self, manifest_dir, split="test", *, mic="mdm", chunk_duration=5.0,
        chunk_shift=None, drop_last=False, sample_rate=16000,
    ):
        if split not in ("train", "dev", "test"):
            raise ValueError("split must be train, dev, or test")
        if isinstance(chunk_duration, bool) or not math.isfinite(chunk_duration) or chunk_duration <= 0:
            raise ValueError("chunk_duration must be positive and finite")
        chunk_shift = chunk_duration if chunk_shift is None else chunk_shift
        if isinstance(chunk_shift, bool) or not math.isfinite(chunk_shift) or not 0 < chunk_shift <= chunk_duration:
            raise ValueError("chunk_shift must be positive and no larger than chunk_duration")
        if type(sample_rate) is not int or sample_rate <= 0 or type(drop_last) is not bool:
            raise ValueError("sample_rate must be a positive integer and drop_last a boolean")
        self.chunk_samples = round(chunk_duration * sample_rate)
        self.shift_samples = round(chunk_shift * sample_rate)
        if self.chunk_samples < 1 or self.shift_samples < 1:
            raise ValueError("Window duration/shift must be at least one sample")
        self.manifest_dir = Path(manifest_dir).expanduser().resolve()
        recordings = RecordingSet.from_file(self.manifest_dir / f"ami-{mic}_recordings_{split}.jsonl.gz")
        labels = SupervisionSet.from_file(self.manifest_dir / f"ami-{mic}_supervisions_{split}.jsonl.gz")
        validate_recordings_and_supervisions(recordings, labels)
        if not len(recordings):
            raise ValueError(f"No recordings in split '{split}'. Prepare meetings from that official split first.")
        self.recordings = sorted(recordings, key=lambda r: r.id)
        self.sample_rate = sample_rate
        self.split = split
        self._labels = defaultdict(list)
        for segment in labels:
            self._labels[segment.recording_id].append(segment)
        self._label_starts, self._label_max_ends, self._speakers = {}, {}, {}
        self.windows = []
        for index, recording in enumerate(self.recordings):
            if recording.sampling_rate != sample_rate:
                raise ValueError(f"{recording.id}: expected {sample_rate} Hz, got {recording.sampling_rate}")
            # Prefix maximum end times allow interval searches that preserve overlaps.
            segments = sorted(self._labels[recording.id], key=lambda s: (s.start, s.speaker, s.id))
            self._labels[recording.id] = segments
            self._label_starts[recording.id] = [s.start for s in segments]
            max_ends, latest = [], -math.inf
            for segment in segments:
                latest = max(latest, segment.end)
                max_ends.append(latest)
            self._label_max_ends[recording.id] = max_ends
            self._speakers[recording.id] = sorted({s.speaker for s in segments})
            start = 0
            while start < recording.num_samples:
                length = min(self.chunk_samples, recording.num_samples - start)
                if length < self.chunk_samples and drop_last:
                    break
                self.windows.append((index, start, length))
                # After the first window covering the end, do not add redundant tails.
                if start + length == recording.num_samples:
                    break
                start += self.shift_samples
        if not self.windows:
            raise ValueError("No windows remain; reduce chunk_duration or set drop_last=False")

    @classmethod
    def from_config(cls, config_path, split="test"):
        config = load_ami_config(config_path)
        return cls.from_options(config, split)

    @classmethod
    def from_options(cls, config, split="test"):
        data = config["data"]
        return cls(data["manifest_dir"], split, mic=data.get("mic", "mdm"),
                   sample_rate=data.get("sample_rate", 16000), **config["dataset"])

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        recording_index, start, length = self.windows[index]
        recording = self.recordings[recording_index]
        channels = []
        for source in recording.sources:
            with sf.SoundFile(source.source) as stream:
                if (stream.channels, stream.samplerate, len(stream)) != (
                    1, recording.sampling_rate, recording.num_samples
                ):
                    raise ValueError(f"Audio changed since preparation: {source.source}")
                stream.seek(start)
                samples = stream.read(length, dtype="float32", always_2d=True)[:, 0]
            if len(samples) != length or not np.isfinite(samples).all():
                raise ValueError(f"Truncated or non-finite audio: {source.source}")
            channels.append(samples)
        begin, end = start / self.sample_rate, (start + length) / self.sample_rate
        first = bisect.bisect_right(self._label_max_ends[recording.id], begin)
        last = bisect.bisect_left(self._label_starts[recording.id], end)
        segments = []
        for segment in self._labels[recording.id][first:last]:
            if segment.end <= begin:
                continue
            local_start, local_end = max(begin, segment.start) - begin, min(end, segment.end) - begin
            words = []
            for word in segment.alignment.get("word", []):
                if word.duration == 0:
                    if begin <= word.start < end:
                        words.append({"start": word.start - begin, "end": word.start - begin, "symbol": word.symbol})
                elif word.end > begin and word.start < end:
                    words.append({"start": max(begin, word.start) - begin,
                                  "end": min(end, word.end) - begin, "symbol": word.symbol})
            segments.append({
                "id": segment.id, "speaker": segment.speaker,
                "start": local_start, "end": local_end,
                "text": " ".join(w["symbol"] for w in words), "words": words,
            })
        return {
            "audio": torch.from_numpy(np.stack(channels)),
            "sample_rate": self.sample_rate, "recording_id": recording.id,
            "start_sample": start, "num_samples": length,
            "channel_ids": recording.channel_ids, "channel_names": recording.channel_names,
            "speaker_ids": list(self._speakers[recording.id]),
            "segments": segments, "sources": None,
        }


def create_dataloader(config_path, split="test") -> DataLoader:
    """Build the Dataset and its required collate_fn from a single configuration."""
    config = load_ami_config(config_path)
    options = {"batch_size": 4, "num_workers": 0, "shuffle": False, "drop_last": False, **config["loader"]}
    if type(options["batch_size"]) is not int or options["batch_size"] <= 0:
        raise ValueError("loader.batch_size must be a positive integer")
    if type(options["num_workers"]) is not int or options["num_workers"] < 0:
        raise ValueError("loader.num_workers must be a nonnegative integer")
    return DataLoader(AMIDataset.from_options(config, split), collate_fn=collate_ami, **options)
