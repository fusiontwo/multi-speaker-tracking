"""Prepare AMI manifests locally, following the stages of Lhotse's AMI recipe.

XML parsing, microphone grouping, official partitions and text normalization are
adapted from https://github.com/lhotse-speech/lhotse (Apache-2.0). See licenses/.
Changes: local manifest types, explicit array selection, strict channel checks,
ZIP reading without extraction, and sample-accurate duration handling.
No Lhotse code is imported or called. Preparing data does not download audio.
"""

from __future__ import annotations

import bisect
import json
import logging
import math
import os
import re
import shutil
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import soundfile as sf

from .manifest import (
    AlignmentItem, AudioSource, Pathlike, Recording, RecordingSet, Seconds,
    SupervisionSegment, SupervisionSet, add_durations, fix_manifests,
    validate_recordings_and_supervisions,
)
from .splits import MEETINGS, PARTITIONS

LOG = logging.getLogger(__name__)
MICS = ("ihm", "ihm-mix", "sdm", "mdm", "mdm8-bf")
MDM_ARRAYS = ("Array1", "Array2")
MDM_CHANNELS = tuple(range(1, 9))
SPLITS = ("train", "dev", "test")


def normalize_text_ami(text: str, normalize: str = "upper") -> str:
    """AMI/Kaldi spelling normalization, implemented without Lhotse."""
    if normalize == "none":
        return text
    if normalize == "upper":
        return text.upper()
    if normalize != "kaldi":
        raise ValueError(f"Unknown normalization: {normalize}")
    text = re.sub(r"[^A-Z0-9']+", " ", text.upper())
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("MM HMM", "MM-HMM").replace("UH HUH", "UH-HUH")
    return re.sub(r"\bO K\b", "OK", text)


def _join_words(words, keep_punctuation=False):
    text = " ".join(words)
    return re.sub(r"\s+([.,!?;:])", r"\1", text) if keep_punctuation else text


class AmiSegmentAnnotation(NamedTuple):
    text: str
    speaker: str
    gender: str
    start_time: Seconds
    end_time: Seconds
    words: list[AlignmentItem]


@contextmanager
def _annotation_reader(path: Pathlike):
    """Yield (XML reader, relative file names) for a directory or an annotation ZIP."""
    path = Path(path)
    if path.is_dir():
        if not (path / "corpusResources/meetings.xml").is_file():
            raise FileNotFoundError(f"Missing corpusResources/meetings.xml under {path}")
        names = [p.relative_to(path).as_posix() for p in path.rglob("*.xml")]
        yield lambda name: ET.parse(path / name).getroot(), names
    elif path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            roots = [n for n in archive.namelist() if n.endswith("corpusResources/meetings.xml")]
            if len(roots) != 1:
                raise ValueError("Annotation ZIP must contain exactly one corpusResources/meetings.xml")
            prefix = roots[0][:-len("corpusResources/meetings.xml")]
            names = [n[len(prefix):] for n in archive.namelist() if n.startswith(prefix)]

            def read_xml(name):
                with archive.open(prefix + name) as stream:
                    return ET.parse(stream).getroot()

            yield read_xml, names
    else:
        raise FileNotFoundError(f"Annotation directory or ZIP not found: {path}")


def split_segment(words, max_words_per_segment=None, merge_consecutive=False, keep_punctuation=False):
    """Split timestamped word tuples on full stops and optionally cap word count.

    This splits annotation text, not waveform windows. Unlike the upstream soft
    comma-based limit, the optional word count here is enforced even without commas.
    """
    if max_words_per_segment is not None and (
        type(max_words_per_segment) is not int or max_words_per_segment <= 0
    ):
        raise ValueError("max_words_per_segment must be a positive integer or null")
    groups, current = [], []
    for word in words:
        punctuation = word[2].strip() in {".", ",", "!", "?", ";", ":"}
        if not punctuation or keep_punctuation:
            current.append(word)
        if word[2].strip() == ".":
            if current:
                groups.append(current)
            current = []
    if current:
        groups.append(current)
    limit = max_words_per_segment
    if merge_consecutive:
        merged = []
        for group in groups:
            if (merged and merged[-1][-1][1] == group[0][0]
                    and (limit is None or len(merged[-1]) + len(group) <= limit)):
                merged[-1].extend(group)
            else:
                merged.append(group)
        groups = merged
    if limit is not None:
        groups = [group[i:i + limit] for group in groups for i in range(0, len(group), limit)]
    return groups


def parse_ami_annotations(
    annotations_dir: Pathlike, normalize="upper", max_words_per_segment=None,
    merge_consecutive=False, keep_punctuation=False, *, meeting_ids=None,
) -> dict[tuple[str, str, int], list[AmiSegmentAnnotation]]:
    """Join meetings.xml, segments/*.xml and words/*.xml using speaker identity.

    Tuple keys are (meeting_id, global_speaker_id, headset_channel). The headset
    channel is only an annotation mapping; it is NOT an array microphone ID.
    Only transcribed words are used: coughs/laughs and untranscribed sounds are not
    dense VAD labels. Each output interval spans its first through last word.
    """
    normalize_text_ami("", normalize)
    split_segment([], max_words_per_segment)
    wanted = None if meeting_ids is None else set(meeting_ids)
    annotations = defaultdict(list)
    with _annotation_reader(annotations_dir) as (read_xml, names):
        speakers = {}
        for meeting in read_xml("corpusResources/meetings.xml"):
            meeting_id = meeting.attrib["observation"]
            for speaker in meeting:
                speakers[(meeting_id, speaker.attrib["nxt_agent"])] = (
                    speaker.attrib["global_name"], int(speaker.attrib["channel"])
                )
        for name in sorted(n for n in names if n.startswith("segments/") and n.endswith(".segments.xml")):
            meeting_id, local_id, _ = Path(name).stem.split(".")
            if wanted is not None and meeting_id not in wanted:
                continue
            if (meeting_id, local_id) not in speakers:
                raise ValueError(f"Missing speaker mapping for {meeting_id}.{local_id}")
            speaker, headset_channel = speakers[(meeting_id, local_id)]
            words = []
            for word in read_xml(f"words/{meeting_id}.{local_id}.words.xml"):
                if word.tag != "w" or "starttime" not in word.attrib or "endtime" not in word.attrib:
                    continue
                start, end = float(word.attrib["starttime"]), float(word.attrib["endtime"])
                if not math.isfinite(start) or not math.isfinite(end):
                    raise ValueError(f"Non-finite word time in {meeting_id}.{local_id}")
                symbol = word.text or ""
                if end < start or not symbol.strip():
                    continue
                if keep_punctuation and word.get("trunc") == "true":
                    symbol += "-"
                words.append((start, end, symbol))
            words.sort(key=lambda w: (w[0], w[1]))
            starts = [w[0] for w in words]
            for segment in read_xml(name):
                if segment.tag != "segment":
                    continue
                begin, end = float(segment.attrib["transcriber_start"]), float(segment.attrib["transcriber_end"])
                if not math.isfinite(begin) or not math.isfinite(end) or end < begin:
                    raise ValueError(f"Invalid segment time in {name}")
                selected = [w for w in words[bisect.bisect_left(starts, begin):bisect.bisect_right(starts, end)]
                            if w[1] <= end]
                for group in split_segment(selected, max_words_per_segment, merge_consecutive, keep_punctuation):
                    aligned = []
                    for w_start, w_end, symbol in group:
                        normalized = normalize_text_ami(symbol, normalize)
                        start = round(w_start * 16000) / 16000
                        duration = add_durations(w_end, -w_start, sampling_rate=16000)
                        if normalized and (duration > 0 or (keep_punctuation and symbol in ".,!?;:")):
                            aligned.append(AlignmentItem(start, duration, normalized))
                    speech = [w for w in aligned if w.duration > 0]
                    if not speech:
                        continue
                    start, end = speech[0].start, max(w.end for w in aligned)
                    annotations[(meeting_id, speaker, headset_channel)].append(AmiSegmentAnnotation(
                        _join_words((w.symbol for w in aligned), keep_punctuation),
                        speaker, speaker[0], start, end, aligned,
                    ))
    return dict(annotations)


def _source_identity(path: Path) -> tuple[str, int, str]:
    array = re.fullmatch(r"(.+)\.(Array[12])-(0[1-8])\.wav", path.name)
    if array:
        meeting, name, number = array.groups()
        return meeting, (int(name[-1]) - 1) * 8 + int(number) - 1, f"{name}-{number}"
    headset = re.fullmatch(r"(.+)\.Headset-(\d+)\.wav", path.name)
    if headset:
        meeting, number = headset.groups()
        return meeting, int(number), f"Headset-{number}"
    if path.name.endswith("_MDM8.wav"):
        return path.name[:-len("_MDM8.wav")], 0, "MDM8"
    if path.name.endswith(".Mix-Headset.wav"):
        return path.name[:-len(".Mix-Headset.wav")], 0, "Mix-Headset"
    raise ValueError(f"Unrecognized AMI filename: {path}")


def prepare_audio_grouped(audio_paths, *, sample_rate=16000) -> RecordingSet:
    """Group mono files by meeting; preserve physical IDs and check every header."""
    grouped = defaultdict(list)
    for path in sorted(Path(p).resolve() for p in audio_paths):
        meeting, channel, name = _source_identity(path)
        grouped[meeting].append((channel, name, path))
    recordings = []
    for meeting, files in sorted(grouped.items()):
        sources, expected = [], None
        for channel, name, path in sorted(files):
            info = sf.info(str(path))
            header = (info.samplerate, info.frames)
            if info.channels != 1 or info.frames <= 0 or info.samplerate != sample_rate:
                raise ValueError(f"Expected nonempty mono {sample_rate} Hz WAV: {path}; got {info}")
            if expected is not None and header != expected:
                raise ValueError(f"Channel length/sample-rate mismatch in {meeting}: {path}")
            expected = header
            sources.append(AudioSource(str(path), [channel], name))
        recordings.append(Recording(meeting, sources, expected[0], expected[1]))
    result = RecordingSet(recordings)
    validate_recordings_and_supervisions(result, SupervisionSet())
    return result


def prepare_audio_single(audio_paths, mic="sdm", *, sample_rate=16000) -> RecordingSet:
    if mic not in ("sdm", "ihm-mix", "mdm8-bf"):
        raise ValueError(f"Not a single-channel AMI mode: {mic}")
    recordings = prepare_audio_grouped(audio_paths, sample_rate=sample_rate)
    if any(len(r.sources) != 1 for r in recordings):
        raise ValueError("Expected exactly one audio file per meeting")
    return recordings


def _prepare_supervision(audio, annotations, *, ihm=False):
    by_meeting = defaultdict(list)
    for (meeting, _, headset_channel), items in annotations.items():
        by_meeting[meeting].extend((headset_channel, item) for item in items)
    segments = []
    for recording in audio:
        items = sorted(by_meeting.get(recording.id, []), key=lambda pair: (pair[1].start_time, pair[1].speaker))
        if not items:
            raise ValueError(f"No transcribed annotations found for {recording.id}")
        for i, (headset_channel, item) in enumerate(items):
            channels = [headset_channel] if ihm else recording.channel_ids
            if not set(channels).issubset(recording.channel_ids):
                raise ValueError(f"Missing headset channel {headset_channel} for {recording.id}")
            segments.append(SupervisionSegment(
                id=f"{recording.id}-{i:06d}", recording_id=recording.id,
                start=item.start_time,
                duration=add_durations(item.end_time, -item.start_time, sampling_rate=recording.sampling_rate),
                channel=channels, speaker=item.speaker, text=item.text, gender=item.gender,
                alignment={"word": item.words},
            ))
    return SupervisionSet(segments)


def prepare_supervision_ihm(audio, annotations):
    return _prepare_supervision(audio, annotations, ihm=True)


def prepare_supervision_other(audio, annotations):
    return _prepare_supervision(audio, annotations)


def _validate_selection(arrays, channels):
    if not arrays or len(set(arrays)) != len(arrays) or not set(arrays).issubset(MDM_ARRAYS):
        raise ValueError("arrays must select Array1, Array2, or both without duplicates")
    if (not channels or any(type(c) is not int or c not in MDM_CHANNELS for c in channels)
            or len(set(channels)) != len(channels)):
        raise ValueError("channels must be unique physical channel numbers 1 through 8")


def prepare_ami(
    data_dir: Pathlike, annotations_dir: Pathlike | None = None,
    output_dir: Pathlike | None = None, mic="mdm", partition="full-corpus",
    normalize_text="kaldi", max_words_per_segment=None, merge_consecutive=False,
    keep_punctuation=False, *, arrays=("Array1",), channels=MDM_CHANNELS,
    sample_rate=16000, meeting_ids=None,
):
    """Prepare locally available AMI meetings; partial corpora keep official splits.

    Missing requested channels are errors. Missing meetings in the overall corpus
    are reported in prepare_summary.json, never reassigned to another split.
    """
    data_dir = Path(data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"AMI data directory not found: {data_dir}")
    if mic not in MICS or partition not in PARTITIONS:
        raise ValueError(f"Invalid mic={mic!r} or partition={partition!r}")
    _validate_selection(arrays, channels)
    if sample_rate != 16000:
        raise ValueError("This recipe expects the AMI 16 kHz release; it does not resample")
    if annotations_dir is None:
        candidates = [data_dir / "ami_public_manual_1.6.2", data_dir / "ami_public_manual_1.6.2.zip"]
        annotations_dir = next((p for p in candidates if p.exists()), None)
    if annotations_dir is None:
        raise FileNotFoundError("Specify annotations_dir containing AMI manual 1.6.2 annotations")
    patterns = {"mdm": "*.Array?-0?.wav", "ihm": "*.Headset-?.wav", "sdm": "*.Array1-01.wav",
                "ihm-mix": "*.Mix-Headset.wav", "mdm8-bf": "*_MDM8.wav"}
    discovered = defaultdict(dict)
    wanted = None if meeting_ids is None else set(meeting_ids)
    if wanted is not None and not wanted:
        raise ValueError("meeting_ids must be null or a nonempty list")
    for path in sorted(data_dir.rglob(patterns[mic])):
        meeting, _, name = _source_identity(path)
        if wanted is not None and meeting not in wanted:
            continue
        if name in discovered[meeting]:
            raise ValueError(f"Duplicate recording file for {meeting}.{name}")
        discovered[meeting][name] = path
    if wanted is not None and wanted - discovered.keys():
        raise FileNotFoundError(f"Requested meetings not found: {sorted(wanted - discovered.keys())}")
    if not discovered:
        raise FileNotFoundError(f"No {mic} recordings under {data_dir}")
    known = set().union(*(set(v) for v in PARTITIONS[partition].values()))
    unknown = set(discovered) - known
    if unknown:
        raise ValueError(f"Meetings outside partition {partition}: {sorted(unknown)}")
    paths = []
    for meeting, available in discovered.items():
        if mic == "mdm":
            required = [f"{array}-{ch:02d}" for array in arrays for ch in channels]
        elif mic == "ihm":
            n = 5 if meeting in ("EN2001a", "EN2001d", "EN2001e") else 4
            required = [f"Headset-{ch}" for ch in range(n)]
        else:
            required = list(available)
        missing = set(required) - available.keys()
        if missing:
            raise FileNotFoundError(f"Missing selected channels for {meeting}: {sorted(missing)}")
        paths.extend(available[name] for name in required)
    LOG.info("Preparing %d meetings / %d channel files", len(discovered), len(paths))
    audio = (prepare_audio_grouped(paths, sample_rate=sample_rate) if mic in ("mdm", "ihm")
             else prepare_audio_single(paths, mic, sample_rate=sample_rate))
    annotations = parse_ami_annotations(
        annotations_dir, normalize_text, max_words_per_segment, merge_consecutive,
        keep_punctuation, meeting_ids=discovered,
    )
    supervisions = (prepare_supervision_ihm(audio, annotations) if mic == "ihm"
                    else prepare_supervision_other(audio, annotations))
    audio, supervisions = fix_manifests(audio, supervisions)
    validate_recordings_and_supervisions(audio, supervisions)
    manifests, counts = {}, {}
    for split in SPLITS:
        ids = set(PARTITIONS[partition][split])
        recordings = audio.filter(lambda r: r.id in ids)
        labels = supervisions.filter(lambda s: s.recording_id in ids)
        manifests[split] = {"recordings": recordings, "supervisions": labels}
        counts[split] = {
            "recordings": len(recordings), "supervisions": len(labels),
            "duration_seconds": sum(r.duration for r in recordings),
            "meeting_ids": [r.id for r in recordings],
            "missing_meetings": sorted(ids - discovered.keys()),
        }
        LOG.info("%s: %d recordings, %d annotations", split, len(recordings), len(labels))
    if output_dir is not None:
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        for split, pair in manifests.items():
            for kind, records in pair.items():
                records.to_file(output_dir / f"ami-{mic}_{kind}_{split}.jsonl.gz")
        summary = {
            "schema_version": 1, "data_dir": str(data_dir),
            "annotations_dir": str(Path(annotations_dir).resolve()),
            "mic": mic, "arrays": list(arrays), "channels": list(channels),
            "partition": partition, "sample_rate": sample_rate, "splits": counts,
            "annotation_kind": "word-derived transcript intervals, not dense VAD or separation targets",
            "normalize_text": normalize_text, "max_words_per_segment": max_words_per_segment,
            "merge_consecutive": merge_consecutive, "keep_punctuation": keep_punctuation,
        }
        (output_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return manifests


def load_ami_config(path: Pathlike) -> dict:
    """Read YAML; resolve all relative paths against the YAML file's directory."""
    import yaml

    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("AMI config must be a YAML mapping")
    sections = {
        "data": {"data_dir", "annotations_dir", "manifest_dir", "mic", "arrays", "channels", "partition", "sample_rate", "meeting_ids"},
        "annotations": {"normalize_text", "max_words_per_segment", "merge_consecutive", "keep_punctuation"},
        "dataset": {"chunk_duration", "chunk_shift", "drop_last"},
        "loader": {"batch_size", "num_workers", "shuffle", "drop_last"},
    }
    if config.keys() - sections.keys():
        raise ValueError(f"Unknown config sections: {config.keys() - sections.keys()}")
    for section, keys in sections.items():
        options = config.setdefault(section, {})
        if not isinstance(options, dict) or options.keys() - keys:
            raise ValueError(f"Invalid options in config section {section}")
    for key in ("data_dir", "manifest_dir"):
        if not config["data"].get(key):
            raise ValueError(f"Missing data.{key}")
    for key in ("data_dir", "annotations_dir", "manifest_dir"):
        if config["data"].get(key) is not None:
            value = Path(config["data"][key]).expanduser()
            config["data"][key] = str((path.parent / value).resolve())
    for section, key in (("annotations", "merge_consecutive"), ("annotations", "keep_punctuation"),
                         ("dataset", "drop_last"), ("loader", "shuffle"), ("loader", "drop_last")):
        if key in config[section] and type(config[section][key]) is not bool:
            raise ValueError(f"{section}.{key} must be a YAML boolean")
    return config


def resumable_download(url: str, filename: Pathlike, force_download=False, missing_ok=False):
    """Optional download helper; incomplete data stays in a .part file.

    A resumed response must start at the requested offset. A server ignoring Range
    causes a full restart, avoiding duplicate/corrupt audio. Never called by prepare_ami.
    """
    import urllib.error

    filename = Path(filename)
    if filename.is_file() and not force_download:
        return filename
    filename.parent.mkdir(parents=True, exist_ok=True)
    part = filename.with_name(filename.name + ".part")
    offset = part.stat().st_size if part.exists() and not force_download else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            resumed = offset > 0 and response.status == 206
            if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError(f"Invalid resume response for {url}")
            before = offset if resumed else 0
            with part.open("ab" if resumed else "wb") as stream:
                shutil.copyfileobj(response, stream)
            expected = response.headers.get("Content-Length")
            if expected is not None and part.stat().st_size - before != int(expected):
                raise IOError(f"Incomplete download: {url}")
        os.replace(part, filename)
    except urllib.error.HTTPError as exc:
        if exc.code == 404 and missing_ok:
            LOG.warning("Download not available: %s", url)
            return None
        raise
    return filename


def download_audio(target_dir, force_download=False, url="https://groups.inf.ed.ac.uk/ami",
                   mic="mdm", *, arrays=("Array1",), channels=MDM_CHANNELS, meeting_ids=None):
    """Explicit optional downloader. Restrict meeting_ids for a small download."""
    if mic not in MICS:
        raise ValueError(f"Unknown microphone mode: {mic}")
    _validate_selection(arrays, channels)
    ids = list(meeting_ids) if meeting_ids is not None else [m for group in MEETINGS.values() for m in group]
    for meeting in ids:
        if not re.fullmatch(r"[A-Z]{2}\d{4}[a-z]?", meeting):
            raise ValueError(f"Invalid meeting ID: {meeting}")
        if mic == "mdm":
            names = [f"{meeting}.{a}-{c:02d}.wav" for a in arrays for c in channels]
        elif mic == "ihm":
            n = 5 if meeting in ("EN2001a", "EN2001d", "EN2001e") else 4
            names = [f"{meeting}.Headset-{c}.wav" for c in range(n)]
        else:
            names = [{"sdm": f"{meeting}.Array1-01.wav", "ihm-mix": f"{meeting}.Mix-Headset.wav",
                      "mdm8-bf": f"{meeting}_MDM8.wav"}[mic]]
        for name in names:
            suffix = f"beamformed/{meeting}/{name}" if mic == "mdm8-bf" else f"{meeting}/audio/{name}"
            resumable_download(f"{url.rstrip('/')}/AMICorpusMirror/amicorpus/{suffix}",
                               Path(target_dir) / meeting / "audio" / name,
                               force_download, missing_ok=mic in ("mdm", "sdm"))


def download_ami(target_dir=".", annotations=None, force_download=False,
                 url="https://groups.inf.ed.ac.uk/ami", mic="mdm", **kwargs):
    """Download only when explicitly invoked by the caller; leaves annotation ZIP intact."""
    target_dir = Path(target_dir).expanduser().resolve()
    download_audio(target_dir, force_download, url, mic, **kwargs)
    annotation_path = Path(annotations) if annotations else target_dir / "ami_public_manual_1.6.2.zip"
    resumable_download(f"{url.rstrip('/')}/AMICorpusAnnotations/ami_public_manual_1.6.2.zip",
                       annotation_path, force_download)
    return target_dir
