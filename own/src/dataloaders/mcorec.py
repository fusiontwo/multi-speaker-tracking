"""Prepare MCoRec's mono camera audio, timed transcripts and conversation groups."""

import json
import re
import subprocess
from pathlib import Path

from .common import recording, save_manifests


def read_vtt(path):
    def seconds(text):
        parts = text.replace(",", ".").split(":")
        return sum(float(value) * 60 ** i for i, value in enumerate(reversed(parts)))
    segments = []
    for block in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n")):
        lines = block.strip().splitlines()
        if not lines or lines[0].startswith(("NOTE", "STYLE", "REGION")):
            continue
        for i, line in enumerate(lines):
            if " --> " not in line:
                continue
            start, end = line.split(" --> ", 1)
            segments.append({"speaker": Path(path).stem, "start": seconds(start),
                "end": seconds(end.split()[0]), "text": " ".join(lines[i + 1:])})
            break
    return segments


def extract_audio(video, output):
    """Select the first camera channel explicitly; retain its native sample rate."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.stem + ".tmp.wav")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video),
                    "-map", "0:a:0", "-af", "pan=mono|c0=c0", "-c:a", "pcm_f32le", str(temp)], check=True)
    temp.replace(output)


def prepare(config):
    raw = Path(config["data"]["raw_dir"])
    splits = {}
    for split, folder in config["data"]["splits"].items():
        root = raw / folder
        if not root.is_dir():
            raise FileNotFoundError(f"Missing MCoRec split: {root}")
        rows = []
        for session in sorted(root.glob("session_*")):
            video, audio = session / "central_video.mp4", session / "central_audio.wav"
            if not audio.exists():
                if not video.exists():
                    raise FileNotFoundError(f"Missing central recording: {session}")
                extract_audio(video, audio)
            labels = []
            for path in sorted((session / "labels").glob("*.vtt")):
                labels.extend(read_vtt(path))
            cluster_path = session / "labels/speaker_to_cluster.json"
            clusters = json.loads(cluster_path.read_text()) if cluster_path.exists() else {}
            if split in ("train", "dev") and (not labels or not clusters):
                raise ValueError(f"Missing MCoRec train/dev labels: {session}")
            rows.append(recording(session.name, [audio], channel_ids=[0], segments=labels,
                metadata={"dataset": "mcorec", "conversation_groups": clusters,
                          "session_metadata": str(session / "metadata.json"),
                          "video": str(video) if video.exists() else None,
                          "audio_channel_policy": "first camera audio channel; no channel averaging"}))
        if not rows:
            raise ValueError(f"No MCoRec sessions in {root}")
        splits[split] = rows
    return save_manifests(config, splits)
