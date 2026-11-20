"""Prepare the original continuous, seven-channel LibriCSS meetings."""

import csv
import re
from pathlib import Path

from .common import recording, save_manifests


def prepare(config):
    raw = Path(config["data"]["raw_dir"])
    root = raw / "for_release" if (raw / "for_release").is_dir() else raw
    splits = {"train": [], "dev": [], "test": []}
    meetings = sorted(root.glob("*/overlap*/record/raw_recording.wav"))
    if not meetings:
        raise FileNotFoundError(f"No original LibriCSS meetings in {root}")
    sessions = set()
    for audio in meetings:
        meeting = audio.parent.parent
        match = re.search(r"_session(\d+)_", meeting.name)
        if not match:
            raise ValueError(f"Cannot identify session: {meeting}")
        session = int(match.group(1))
        sessions.add((meeting.parent.name, session))
        split = "dev" if session in config["data"].get("dev_sessions", [0]) else "test"
        with (meeting / "transcription/meeting_info.txt").open() as stream:
            labels = [{"start": float(row["start_time"]), "end": float(row["end_time"]),
                       "speaker": row["speaker"], "text": row["transcription"],
                       "utterance_id": row["utterance_id"]}
                      for row in csv.DictReader(stream, delimiter="\t")]
        splits[split].append(recording(meeting.name, [audio], channel_ids=list(range(7)),
            segments=labels, expected_rate=16000, metadata={
                "dataset": "libricss", "condition": meeting.parent.name, "session": session,
                "clean_reference": str(meeting / "clean/each_spk.wav"),
                "target_note": "Playback references are not treated as sample-aligned microphone targets."}))
    if config["data"].get("require_complete", True):
        expected = {(c, s) for c in ("0L", "0S", "OV10", "OV20", "OV30", "OV40") for s in range(10)}
        if sessions != expected:
            raise ValueError(f"Incomplete LibriCSS corpus: missing {sorted(expected - sessions)}")
    return save_manifests(config, splits, extra={"split_policy": "session 0 dev; sessions 1-9 test; no train"})
