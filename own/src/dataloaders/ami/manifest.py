"""Small local manifest types used by the AMI recipe (no Lhotse dependency).

Recording metadata never contains waveform samples. Times in manifests are seconds
on the original meeting timeline; channel IDs are zero-based physical array slots.
These types implement the operations this project needs, not the entire Lhotse API.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Generic, Iterable, Iterator, TypeVar

Pathlike = str | Path
Seconds = float
LOG = logging.getLogger(__name__)


def add_durations(*durations: float, sampling_rate: int) -> float:
    """Add times on an integer sample grid to avoid accumulated float error."""
    if sampling_rate <= 0 or not all(math.isfinite(x) for x in durations):
        raise ValueError("Durations must be finite and sampling_rate must be positive")
    return sum(round(x * sampling_rate) for x in durations) / sampling_rate


@dataclass
class AudioSource:
    source: str
    channels: list[int]
    name: str
    type: str = "file"


@dataclass
class Recording:
    id: str
    sources: list[AudioSource]
    sampling_rate: int
    num_samples: int

    @property
    def duration(self) -> float:
        return self.num_samples / self.sampling_rate

    @property
    def channel_ids(self) -> list[int]:
        return [ch for source in self.sources for ch in source.channels]

    @property
    def channel_names(self) -> list[str]:
        return [source.name for source in self.sources]

    def to_dict(self) -> dict:
        return {**asdict(self), "duration": self.duration}

    @classmethod
    def from_dict(cls, data: dict) -> Recording:
        data = dict(data)
        duration = data.pop("duration", None)
        data["sources"] = [AudioSource(**source) for source in data["sources"]]
        obj = cls(**data)
        if duration is not None and not math.isclose(duration, obj.duration, abs_tol=1e-8):
            raise ValueError(f"Inconsistent duration for {obj.id}")
        return obj


@dataclass
class AlignmentItem:
    start: float
    duration: float
    symbol: str

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass
class SupervisionSegment:
    id: str
    recording_id: str
    start: float
    duration: float
    channel: list[int]
    speaker: str
    text: str = ""
    language: str = "English"
    gender: str | None = None
    alignment: dict[str, list[AlignmentItem]] = field(default_factory=dict)

    @property
    def end(self) -> float:
        return self.start + self.duration

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SupervisionSegment:
        data = dict(data)
        data["alignment"] = {
            key: [AlignmentItem(**word) for word in words]
            for key, words in data.get("alignment", {}).items()
        }
        return cls(**data)


T = TypeVar("T", Recording, SupervisionSegment)


class ManifestSet(Generic[T]):
    """Ordered records with unique IDs and compressed JSONL persistence."""

    record_type: type

    def __init__(self, records: Iterable[T] = ()):
        self._records = {}
        for record in records:
            if record.id in self._records:
                raise ValueError(f"Duplicate manifest ID: {record.id}")
            self._records[record.id] = record

    def __iter__(self) -> Iterator[T]:
        return iter(self._records.values())

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, record_id: str) -> T:
        return self._records[record_id]

    def filter(self, predicate: Callable[[T], bool]):
        return type(self)(record for record in self if predicate(record))

    def to_file(self, path: Pathlike) -> None:
        """Replace one manifest atomically; empty splits produce valid empty files."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        os.close(fd)
        try:
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(name, "wt", encoding="utf-8") as stream:
                for record in self:
                    stream.write(json.dumps(record.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)

    @classmethod
    def from_file(cls, path: Pathlike):
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        records = []
        with opener(path, "rt", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    records.append(cls.record_type.from_dict(json.loads(line)))
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError(f"Invalid manifest {path}:{line_number}: {exc}") from exc
        return cls(records)


class RecordingSet(ManifestSet[Recording]):
    record_type = Recording

    @classmethod
    def from_recordings(cls, recordings: Iterable[Recording]) -> RecordingSet:
        return cls(recordings)


class SupervisionSet(ManifestSet[SupervisionSegment]):
    record_type = SupervisionSegment

    @classmethod
    def from_segments(cls, segments: Iterable[SupervisionSegment]) -> SupervisionSet:
        return cls(segments)


def fix_manifests(recordings: RecordingSet, supervisions: SupervisionSet):
    """Drop orphan/outside labels and clip labels and words at audio boundaries.

    Recordings without speech labels are retained. Channel or audio corruption is
    never repaired here; validate_recordings_and_supervisions reports it instead.
    """
    by_id = {r.id: r for r in recordings}
    fixed = []
    changed = 0
    for segment in supervisions:
        if not all(math.isfinite(t) for t in (segment.start, segment.duration)):
            raise ValueError(f"Non-finite annotation time: {segment.id}")
        recording = by_id.get(segment.recording_id)
        if recording is None or segment.duration <= 0:
            changed += 1
            continue
        start, end = max(0.0, segment.start), min(recording.duration, segment.end)
        if end <= start:
            changed += 1
            continue
        if start == segment.start and end == segment.end:
            fixed.append(segment)
            continue
        changed += 1
        alignment = {}
        for kind, words in segment.alignment.items():
            kept = []
            for word in words:
                if word.duration == 0 and start <= word.start <= end:
                    kept.append(word)
                elif word.end > start and word.start < end:
                    w_start, w_end = max(start, word.start), min(end, word.end)
                    kept.append(replace(word, start=w_start, duration=w_end - w_start))
            alignment[kind] = kept
        text = " ".join(w.symbol for w in alignment["word"]) if "word" in alignment else segment.text
        fixed.append(replace(segment, start=start, duration=end - start, alignment=alignment, text=text))
    if changed:
        LOG.warning("Clipped or dropped %d annotations at recording boundaries", changed)
    return recordings, SupervisionSet(fixed)


def validate_recordings_and_supervisions(
    recordings: RecordingSet, supervisions: SupervisionSet, *, check_audio: bool = False
) -> None:
    """Validate IDs, channel mappings, time bounds, and optionally every WAV header."""
    by_id = {r.id: r for r in recordings}
    for recording in recordings:
        if not recording.id or type(recording.sampling_rate) is not int or recording.sampling_rate <= 0:
            raise ValueError(f"Invalid recording sample rate: {recording.id}")
        if type(recording.num_samples) is not int or recording.num_samples <= 0:
            raise ValueError(f"Empty or invalid recording: {recording.id}")
        ids = recording.channel_ids
        if not ids or len(ids) != len(set(ids)) or any(type(ch) is not int or ch < 0 for ch in ids):
            raise ValueError(f"Invalid channel IDs: {recording.id}")
        if len(set(recording.channel_names)) != len(recording.sources):
            raise ValueError(f"Duplicate channel names: {recording.id}")
        for source in recording.sources:
            if source.type != "file" or len(source.channels) != 1 or not source.name:
                raise ValueError(f"Expected one named mono file per source: {recording.id}")
            if check_audio:
                import soundfile as sf

                info = sf.info(source.source)
                if (info.channels, info.samplerate, info.frames) != (
                    1, recording.sampling_rate, recording.num_samples
                ):
                    raise ValueError(f"Channel header mismatch: {source.source}")
    for segment in supervisions:
        if segment.recording_id not in by_id:
            raise ValueError(f"Annotation {segment.id} refers to missing recording {segment.recording_id}")
        recording = by_id[segment.recording_id]
        tolerance = 1 / recording.sampling_rate
        if not all(math.isfinite(t) for t in (segment.start, segment.duration)):
            raise ValueError(f"Invalid annotation time: {segment.id}")
        if segment.start < 0 or segment.duration <= 0 or segment.end > recording.duration + tolerance:
            raise ValueError(f"Annotation outside recording: {segment.id}")
        if (not segment.speaker or not segment.channel
                or len(set(segment.channel)) != len(segment.channel)
                or not set(segment.channel).issubset(recording.channel_ids)):
            raise ValueError(f"Invalid speaker/channel mapping: {segment.id}")
        for words in segment.alignment.values():
            for word in words:
                if (not all(math.isfinite(t) for t in (word.start, word.duration))
                        or word.duration < 0 or word.start < segment.start - tolerance
                        or word.end > segment.end + tolerance):
                    raise ValueError(f"Invalid word alignment: {segment.id}")
