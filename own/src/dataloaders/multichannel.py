"""Lazy waveform windows with physical channels, overlapping labels and metadata."""

import bisect
import gzip
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader

from .common import load_config


class MultichannelDataset(Dataset):
    def __init__(self, manifest_dir, split="test", *, chunk_duration=5.0,
                 chunk_shift=None, drop_last=False, channels=None):
        shift = chunk_duration if chunk_shift is None else chunk_shift
        if (not math.isfinite(chunk_duration) or not math.isfinite(shift)
                or not 0 < shift <= chunk_duration):
            raise ValueError("Require 0 < chunk_shift <= chunk_duration")
        if type(drop_last) is not bool:
            raise ValueError("drop_last must be boolean")
        if channels is not None and (not channels or len(set(channels)) != len(channels)):
            raise ValueError("channels must contain unique physical channel IDs")
        self.channels = channels
        self.recordings, self.ends, self.geometry = [], [], []
        with gzip.open(Path(manifest_dir) / f"{split}.jsonl.gz", "rt") as stream:
            for line in stream:
                row = json.loads(line)
                width = round(chunk_duration * row["sample_rate"])
                step = round(shift * row["sample_rate"])
                if min(width, step) < 1:
                    raise ValueError("Window and shift must be at least one sample")
                size = row["num_samples"]
                count = max(0, 1 + (size - width) // step) if drop_last else 1 + max(0, math.ceil((size - width) / step))
                if not count:
                    continue
                if channels is not None and not set(channels).issubset(row["channel_ids"]):
                    raise ValueError(f"Requested channels missing in {row['id']}")
                self.recordings.append(row)
                self.geometry.append((width, step))
                self.ends.append((self.ends[-1] if self.ends else 0) + count)
        if not self.recordings:
            raise ValueError(f"No recordings/windows in split {split!r}; prepare that split first")

    @classmethod
    def from_config(cls, config_path, split="test"):
        config = load_config(config_path)
        return cls(config["data"]["manifest_dir"], split, **config.get("dataset", {}))

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect.bisect_right(self.ends, index)
        row = self.recordings[i]
        width, step = self.geometry[i]
        start = (index - (self.ends[i - 1] if i else 0)) * step
        length = min(width, row["num_samples"] - start)
        ids = row["channel_ids"] if self.channels is None else self.channels
        audio_by_id = {}
        for source in row["audio_files"]:
            if not set(ids).intersection(source["channel_ids"]):
                continue
            with sf.SoundFile(source["path"]) as stream:
                if (stream.samplerate, len(stream), stream.channels) != (
                        row["sample_rate"], row["num_samples"], len(source["file_channels"])):
                    raise ValueError(f"Audio changed after preparation: {source['path']}")
                stream.seek(start)
                samples = stream.read(length, dtype="float32", always_2d=True)
            if len(samples) != length or not np.isfinite(samples).all():
                raise ValueError(f"Invalid waveform in {source['path']}")
            for channel, physical in zip(source["file_channels"], source["channel_ids"]):
                audio_by_id[physical] = samples[:, channel]
        begin, end = start / row["sample_rate"], (start + length) / row["sample_rate"]
        segments = []
        for segment in row["segments"]:
            if segment["end"] <= begin or segment["start"] >= end:
                continue
            clipped = {**segment, "start": max(segment["start"], begin) - begin,
                       "end": min(segment["end"], end) - begin}
            if "words" in segment:
                clipped["words"] = [{**w, "start": max(w["start"], begin) - begin,
                    "end": min(w["end"], end) - begin} for w in segment["words"]
                    if w["start"] < end and w["end"] > begin]
            segments.append(clipped)
        target = None
        if row.get("target"):
            with sf.SoundFile(row["target"]) as stream:
                if (stream.samplerate, len(stream), stream.channels) != (row["sample_rate"], row["num_samples"], 1):
                    raise ValueError("Target changed after preparation")
                stream.seek(start)
                samples = stream.read(length, dtype="float32", always_2d=True).T
            if samples.shape != (1, length) or not np.isfinite(samples).all():
                raise ValueError("Invalid target waveform")
            target = torch.from_numpy(samples.copy())
        return {"audio": torch.from_numpy(np.stack([audio_by_id[c] for c in ids])),
                "sample_rate": row["sample_rate"], "num_samples": length,
                "recording_id": row["id"], "start_sample": start,
                "channel_ids": list(ids), "channel_names": [f"ch{c}" for c in ids],
                "speaker_ids": sorted({s["speaker"] for s in row["segments"]}),
                "segments": segments, "sources": target, "metadata": row["metadata"]}


def collate_multichannel(samples):
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    first = samples[0]
    for item in samples:
        if (item["sample_rate"], item["channel_ids"]) != (first["sample_rate"], first["channel_ids"]):
            raise ValueError("Batch has different sample rates or channel layouts")
        if item["audio"].shape != (len(item["channel_ids"]), item["num_samples"]):
            raise ValueError("Invalid audio shape")
    lengths = torch.tensor([s["num_samples"] for s in samples])
    audio = torch.zeros(len(samples), len(first["channel_ids"]), int(lengths.max()))
    mask = torch.arange(audio.shape[-1])[None, :] < lengths[:, None]
    available = [s["sources"] is not None for s in samples]
    if any(available) and not all(available):
        raise ValueError("Cannot mix samples with and without targets")
    targets = torch.zeros(len(samples), 1, audio.shape[-1]) if all(available) else None
    for i, item in enumerate(samples):
        audio[i, :, :item["num_samples"]] = item["audio"]
        if targets is not None:
            targets[i, :, :item["num_samples"]] = item["sources"]
    result = {key: [s[key] for s in samples] for key in (
        "recording_id", "start_sample", "channel_ids", "channel_names", "speaker_ids", "segments", "metadata")}
    return {**result, "audio": audio, "audio_mask": mask, "num_samples": lengths,
            "sample_rate": first["sample_rate"], "sources": targets}


def create_multichannel_dataloader(config_path, split="test"):
    config = load_config(config_path)
    dataset = MultichannelDataset(config["data"]["manifest_dir"], split, **config.get("dataset", {}))
    return DataLoader(dataset, collate_fn=collate_multichannel, **config.get("loader", {}))
