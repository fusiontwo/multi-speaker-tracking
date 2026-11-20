"""Configuration and recording manifests shared by the public array datasets."""

import gzip
import json
import math
import os
from pathlib import Path

import soundfile as sf
import yaml


def load_config(path):
    path = Path(path).expanduser().resolve()
    with path.open() as stream:
        config = yaml.safe_load(stream)
    if config.get("name") not in ("libricss", "notsofar", "realman", "mcorec"):
        raise ValueError("Unknown dataset name")
    for key in ("root", "raw_dir", "manifest_dir"):
        value = Path(config["data"][key]).expanduser()
        config["data"][key] = str((path.parent / value).resolve())
    local = config.get("download", {}).get("local_source")
    if local:
        config["download"]["local_source"] = str((path.parent / local).resolve())
    config["config_path"] = str(path)
    return config


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def recording(recording_id, paths, *, channel_ids, segments=None, metadata=None,
              expected_rate=None, target=None):
    """Validate synchronous audio headers without decoding entire recordings."""
    infos = [sf.info(str(path)) for path in paths]
    if not infos or infos[0].frames <= 0:
        raise ValueError(f"Empty recording: {recording_id}")
    rate, length = infos[0].samplerate, infos[0].frames
    if expected_rate is not None and rate != expected_rate:
        raise ValueError(f"{recording_id}: expected {expected_rate} Hz, got {rate}")
    if any((info.samplerate, info.frames) != (rate, length) for info in infos):
        raise ValueError(f"Unsynchronized channels in {recording_id}")
    if len(paths) > 1 and any(info.channels != 1 for info in infos):
        raise ValueError(f"Expected individual mono channel files: {recording_id}")
    if sum(info.channels for info in infos) != len(channel_ids):
        raise ValueError(f"Unexpected channel count: {recording_id}")
    if len(set(channel_ids)) != len(channel_ids):
        raise ValueError(f"Duplicate channel IDs: {recording_id}")
    sources = []
    offset = 0
    for path, info in zip(paths, infos):
        sources.append({"path": str(Path(path).resolve()), "file_channels": list(range(info.channels)),
                        "channel_ids": channel_ids[offset:offset + info.channels]})
        offset += info.channels
    labels = []
    clipped = 0
    for segment in segments or []:
        start, end = float(segment["start"]), float(segment["end"])
        if not all(math.isfinite(t) for t in (start, end)) or end <= start:
            raise ValueError(f"Invalid annotation time in {recording_id}: {start}, {end}")
        if start < 0 or end > length / rate:
            clipped += 1
        start, end = max(start, 0), min(end, length / rate)
        if end > start:
            labels.append({**segment, "start": start, "end": end})
    result = {"id": recording_id, "sample_rate": rate, "num_samples": length,
              "audio_files": sources, "channel_ids": channel_ids,
              "segments": sorted(labels, key=lambda x: (x["start"], x["speaker"])),
              "metadata": {**(metadata or {}), "clipped_annotations": clipped}, "target": None}
    if target:
        info = sf.info(str(target))
        if (info.samplerate, info.frames, info.channels) != (rate, length, 1):
            raise ValueError(f"Target is not sample-aligned with {recording_id}")
        result["target"] = str(Path(target).resolve())
    return result


def save_manifests(config, records, *, extra=None):
    """Write each explicit split and a summary, including empty official splits."""
    directory = Path(config["data"]["manifest_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"dataset": config["name"], "splits": {}, **(extra or {})}
    for split, rows in records.items():
        rows = sorted(rows, key=lambda row: row["id"])
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate recording IDs in {split}")
        path = directory / f"{split}.jsonl.gz"
        temp = path.with_name(path.name + ".tmp")
        with gzip.open(temp, "wt", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(temp, path)
        summary["splits"][split] = {"recordings": len(rows),
            "hours": sum(r["num_samples"] / r["sample_rate"] for r in rows) / 3600,
            "segments": sum(len(r["segments"]) for r in rows)}
    write_json(directory / "prepare_summary.json", summary)
    (directory / "prepare_config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True))
    return summary


def validate_prepared(config):
    """Decode the first and last window of each prepared nonempty split."""
    from .multichannel import MultichannelDataset, collate_multichannel
    directory = Path(config["data"]["manifest_dir"])
    summary = json.loads((directory / "prepare_summary.json").read_text())
    checked = {}
    for split, info in summary["splits"].items():
        if not info["recordings"]:
            checked[split] = {"recordings": 0, "status": "empty_official_split"}
            continue
        dataset = MultichannelDataset(directory, split, **config.get("dataset", {}))
        batch = collate_multichannel([dataset[0], dataset[-1]])
        checked[split] = {"recordings": info["recordings"], "windows": len(dataset),
                          "audio_shape": list(batch["audio"].shape), "sample_rate": batch["sample_rate"],
                          "target_shape": list(batch["sources"].shape) if batch["sources"] is not None else None}
    write_json(directory / "validation_summary.json", checked)
    return checked
