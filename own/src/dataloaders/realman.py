"""Prepare native-rate RealMAN microphone channels and direct-path references."""

import csv
from pathlib import Path

from .common import recording, save_manifests


def prepare(config):
    raw = Path(config["data"]["raw_dir"])
    splits = {}
    for split, folder in config["data"]["splits"].items():
        root = raw / folder
        if not root.exists():
            raise FileNotFoundError(f"Missing RealMAN split: {root}")
        annotations = {}
        for csv_path in sorted(root.glob("*_source_location.csv")):
            with csv_path.open() as stream:
                for row in csv.DictReader(stream):
                    key = Path(row["filename"]).stem
                    if key in annotations:
                        raise ValueError(f"Duplicate RealMAN location row: {key}")
                    annotations[key] = {"csv_path": str(csv_path), "original": row}
        kind = "ma_speech" if folder == "train" or folder.endswith("_raw") else "ma_noisy_speech"
        rows = []
        for first in sorted((root / kind).rglob("*_CH0.flac")):
            stem = first.stem.removesuffix("_CH0")
            paths = [first.with_name(f"{stem}_CH{i}.flac") for i in range(32)]
            if any(not p.exists() for p in paths):
                raise FileNotFoundError(f"Incomplete 32-channel recording: {first}")
            relative = first.relative_to(root / kind)
            target = root / "dp_speech" / relative.parent / (stem + ".flac")
            location = annotations.get(stem)
            if location is None and not folder.endswith("_raw"):
                raise ValueError(f"Missing source location: {stem}")
            if not target.exists() and not folder.endswith("_raw"):
                raise FileNotFoundError(f"Missing direct-path target: {target}")
            rows.append(recording(stem, paths, channel_ids=list(range(32)),
                target=target if target.exists() else None, metadata={
                    "dataset": "realman", "scene": relative.parts[0],
                    "motion": relative.parts[1], "speaker": relative.parts[2],
                    "location": location, "location_rate_hz": 10,
                    "target_type": "channel-0 direct-path speech",
                    "noise_root": str(root / "ma_noise")}))
        if not rows:
            raise ValueError(f"No extracted RealMAN channel groups in {root / kind}")
        if annotations and {row["id"] for row in rows} != set(annotations):
            raise ValueError(f"Incomplete {split}: extracted recordings do not match the location CSV inventory")
        splits[split] = rows
    return save_manifests(config, splits)
