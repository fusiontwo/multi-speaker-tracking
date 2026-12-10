"""Read whole-recording target-speaker activity for the ASR adapters."""
import math


def read_turns(raw, recording, audio_seconds):
    turns = []
    for line, text in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not text.strip() or text.lstrip().startswith("#"):
            continue
        fields = text.split()
        if len(fields) < 8 or fields[:3] != ["SPEAKER", recording, "1"]:
            raise ValueError(f"RTTM line {line} must describe {recording!r} on channel 1")
        start, duration = map(float, fields[3:5])
        end = start + duration
        # RTTM writers commonly round to milliseconds.
        if not (math.isfinite(end) and 0 <= start < audio_seconds and duration > 0
                and end <= audio_seconds + 0.0005):
            raise ValueError(f"RTTM interval on line {line} is outside the recording or invalid")
        turns.append(dict(start=start, end=min(end, audio_seconds), speaker=fields[7]))
    return sorted(turns, key=lambda turn: turn["start"])
