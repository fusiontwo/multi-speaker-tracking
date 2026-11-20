"""Prepare NOTSOFAR recorded meetings while keeping official release boundaries."""

import json
from pathlib import Path

from .common import recording, save_manifests


def prepare(config):
    raw = Path(config["data"]["raw_dir"])
    splits = {}
    for split, prefix in config["data"]["splits"].items():
        root = raw / prefix
        if not root.is_dir():
            raise FileNotFoundError(f"Missing official {split} directory: {root}")
        rows = []
        for meeting in sorted(root.glob("MTG_*")):
            requested = config["data"].get("meeting_ids")
            if requested is not None and meeting.name not in requested:
                continue
            labels_path = meeting / "gt_transcription.json"
            if not labels_path.exists():
                raise FileNotFoundError(f"Missing released ground truth: {labels_path}")
            labels = []
            for item in json.loads(labels_path.read_text()):
                labels.append({"start": float(item["start_time"]), "end": float(item["end_time"]),
                    "speaker": str(item["speaker_id"]), "text": item["text"],
                    "words": [{"symbol": word, "start": float(start), "end": float(end)}
                              for word, start, end in item.get("word_timing", [])]})
            for device in sorted(meeting.glob("mc_*")):
                if not device.is_dir():
                    continue
                paths = [device / f"ch{i}.wav" for i in range(7)]
                if any(not p.is_file() for p in paths):
                    raise FileNotFoundError(f"Expected all seven ch0-ch6 WAVs in {device}")
                rows.append(recording(f"{meeting.name}/{device.name}", paths,
                    channel_ids=list(range(7)), segments=labels, expected_rate=16000,
                    metadata={"dataset": "notsofar", "meeting_id": meeting.name,
                              "device": device.name, "release": root.parent.name,
                              "meeting_metadata": str(meeting / "gt_meeting_metadata.json"),
                              "devices_metadata": str(meeting / "devices.json")}))
        if not rows:
            raise ValueError(f"No multichannel recordings in {root}")
        if config["data"].get("meeting_ids") is not None:
            found = {row["metadata"]["meeting_id"] for row in rows}
            if found != set(config["data"]["meeting_ids"]):
                raise ValueError(f"Requested meetings missing from {split}")
        else:
            meeting_count = len({row["metadata"]["meeting_id"] for row in rows})
            expected = config["data"].get("expected_meetings", {}).get(split)
            devices = config["data"].get("expected_devices", {}).get(split)
            if expected is not None and meeting_count != expected:
                raise ValueError(f"Incomplete {split}: {meeting_count}/{expected} meetings")
            if devices is not None and len(rows) != devices:
                raise ValueError(f"Incomplete {split}: {len(rows)}/{devices} devices")
        splits[split] = rows
    return save_manifests(config, splits)
