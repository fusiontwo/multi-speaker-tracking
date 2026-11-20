#!/usr/bin/env python3
"""Read-only receipt audit of the first ten seconds of every started turn.

Handles this recorder's unfinished 44-byte PCM WAV header without modifying it.
The recorder's final full-turn validation remains authoritative.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

import conference as c
from export_ground_truth import energy_envelope


def inspect(folder):
    run = json.loads((folder / "run.json").read_text())
    stage = run["stages"].get("main")
    if not stage or not stage.get("recording_folder"):
        return dict(status="main_not_started")
    raw = next((Path(stage["recording_folder"]) / "raw").glob("*.wav"))
    plan = json.loads((folder / "session.json").read_text())
    results = []
    with raw.open("rb") as source:
        header = source.read(44)
        if header[:4] != b"RIFF" or header[36:40] != b"data":
            raise ValueError("Expected recorder's canonical PCM WAV header")
        fmt, channels, rate, _, align, bits = struct.unpack_from("<HHIIHH", header, 20)
        if (fmt, channels, align, bits) != (1, 16, 64, 32):
            raise ValueError("Expected sixteen-channel PCM32")
        seconds = (raw.stat().st_size - 44) / (rate * align)
        for event in plan["events"]:
            length = min(10., event["end"] - event["start"])
            if event["start"] + length + 3 > seconds:
                continue
            track = Path(run["playback_session"]) / f"speaker_{event['output']:02d}.wav"
            ref = energy_envelope(track, event["start"], event["start"] + length, 1)
            source.seek(44 + round(event["start"] * rate) * align)
            data = source.read(round((length + 3) * rate) * align)
            x = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2**31
            x = x[:len(x) // (16 * (rate // 50)) * 16 * (rate // 50)].reshape(-1, rate // 50, 16)
            obs = np.sqrt(np.mean(x*x, axis=(1, 2))).astype(float)
            ref -= ref.mean()
            n = len(ref)
            sums = np.convolve(obs, np.ones(n), "valid")
            squares = np.convolve(obs*obs, np.ones(n), "valid")
            scores = np.correlate(obs, ref, "valid") / (np.linalg.norm(ref) * np.sqrt(np.maximum(squares-sums*sums/n, 1e-30)))
            best = int(np.argmax(scores))
            results.append(dict(turn_id=event["turn_id"], output=event["output"],
                                correlation=float(scores[best]), offset_seconds=best/50,
                                passed=bool(scores[best] >= .35 and best not in (0, len(scores)-1))))
    report = dict(captured_seconds=seconds, checked_turns=len(results), turns=results,
                  scope="First ten seconds per turn, pooled microphone energy; read-only live diagnostic")
    c.dump(folder / "live_receipt.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(inspect(parser.parse_args().run), ensure_ascii=False))
