"""Test whether weak high-frequency energy predicts errors in the published LibriCSS pipeline."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import rfft

from evaluation.intervals import (
    activity_segments,
    by_speaker,
    duration,
    intersect,
    merge,
)
from evaluation.io import digest, read_rttm_recording
from evaluation.rebuild.benchmark import registered_ids
from evaluation.metrics import diarization
from evaluation.rebuild.libricss_paper_score import ARMS, reference
from evaluation.rebuild.score import interval_ratio


def speaker_bands(wav, solo):
    window = np.hanning(512).astype(np.float32)[None, :, None]
    freq = np.fft.rfftfreq(512, 1 / 16000)
    low = (freq >= 300) & (freq < 1500)
    high = (freq >= 1500) & (freq < 7500)
    rows = {}
    with sf.SoundFile(wav) as sound:
        if sound.channels != 7 or sound.samplerate != 16000:
            raise ValueError(wav)
        for speaker, intervals in solo.items():
            energy = np.zeros(2)
            frames = 0
            for start, end in intervals:
                lo, hi = int(np.ceil(start * 16000)), int(np.floor(end * 16000))
                count = (hi - lo) // 512
                sound.seek(lo)
                for offset in range(0, count, 32):
                    block = sound.read(512 * min(32, count - offset), dtype="float32")
                    x = block[:, [1, 3, 4, 6]].reshape(-1, 512, 4) * window
                    power = np.abs(rfft(x, axis=1)) ** 2
                    energy += [
                        power[:, low].sum(dtype=float),
                        power[:, high].sum(dtype=float),
                    ]
                frames += count
            if frames and min(energy) > 0:
                rows[speaker] = dict(
                    frames=frames,
                    solo_seconds=duration(intervals),
                    high_to_low_db=10 * np.log10(energy[1] / energy[0]),
                )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "runs", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--complete", action="store_true")
    a = p.parse_args()
    expected = registered_ids("libricss")
    meetings, parents = {}, defaultdict(lambda: defaultdict(float))
    with a.manifest.open() as f:
        for item in map(json.loads, f):
            sid = item["session"]
            root = a.runs / sid
            if item["dataset"] != "libricss" or not (root / "receipt.json").is_file():
                continue
            if sid not in expected or sid in meetings:
                raise ValueError(f"Unknown or duplicated LibriCSS recording {sid}")
            receipt = json.loads((root / "receipt.json").read_text())
            wav = Path(item["recordings"][0]["audio_paths"][0])
            if (
                receipt["channels"] != [1, 3, 4, 6]
                or digest(wav) != receipt["audio_sha256"]
            ):
                raise ValueError(sid)
            gold = reference(wav.parents[1] / "transcription/meeting_info.txt")
            uem = item["uem"] or [[0, item["recordings"][0]["duration"]]]
            solo = defaultdict(list)
            for start, end, active in activity_segments(by_speaker(gold, uem), uem):
                if len(active) == 1:
                    solo[next(iter(active))].append((start, end))
            rows = speaker_bands(wav, solo)
            if len(rows) < 2:
                raise ValueError(
                    f"Insufficient independently measurable speakers in {sid}"
                )
            lowest = min(rows, key=lambda s: rows[s]["high_to_low_db"])
            parent = re.search(r"session(\d+)_", sid)[1]
            for arm, label in ARMS.items():
                path = root / f"diarization_estimates_{label}_libricss.rttm"
                if digest(path) != receipt["rttm_sha256"][path.name]:
                    raise ValueError(path)
                pred = read_rttm_recording(path, sid)
                mapping = diarization(gold, pred, uem)["mapping"]
                turns = by_speaker(pred, uem)
                any_activity = merge(
                    [turn for intervals in turns.values() for turn in intervals]
                )
                for speaker, r in rows.items():
                    same = [
                        turn
                        for k, intervals in turns.items()
                        if mapping.get(k) == speaker
                        for turn in intervals
                    ]
                    r[arm] = {
                        "no_activity": 1
                        - duration(intersect(solo[speaker], any_activity))
                        / r["solo_seconds"],
                        "no_correct_id": 1
                        - duration(intersect(solo[speaker], same)) / r["solo_seconds"],
                    }
                for outcome, rate in rows[lowest][arm].items():
                    others = np.mean(
                        [r[arm][outcome] for spk, r in rows.items() if spk != lowest]
                    )
                    parents[parent][f"{arm}_{outcome}_excess"] += rate - others
            parents[parent]["recordings"] += 1
            meetings[sid] = {"lowest_band_ratio_speaker": lowest, "speakers": rows}
    if not meetings or (a.complete and set(meetings) != expected):
        raise ValueError(f"Completed {len(meetings)}/60 recordings")
    for row in parents.values():
        for outcome in ("no_activity", "no_correct_id"):
            row[f"refined_minus_embedding_{outcome}_excess"] = (
                row[f"refined_{outcome}_excess"] - row[f"embedding_{outcome}_excess"]
            )
    summary = {
        k: interval_ratio(list(parents.values()), k, "recordings")
        for k in next(iter(parents.values()))
        if k != "recordings"
    }
    a.out.write_text(
        json.dumps(
            {
                "recordings": len(meetings),
                "complete": set(meetings) == expected,
                "protocol": "Select the lowest 1.5–7.5 kHz / 0.3–1.5 kHz energy ratio among speakers per recording in reference solo speech. Pool linear energies over the four actual input microphones, non-overlapping 32 ms Hann windows entirely within each solo interval. No model output enters selection.",
                "contrast": "Solo-time error rate for the lowest-ratio speaker minus the mean rate of other speakers. Equal speakers within the comparison group and equal recordings, 95% CI by resampling parent sessions. A missing correct ID includes complete inactivity. Global recording ID assignment is for scoring only.",
                "limitation": "Observed spectrum reflects voice, playback, microphone and room. Playback device identity and fault cause are not labeled by this metric.",
                "paper": "https://arxiv.org/html/2506.16228v1",
                "summary": summary,
                "meetings": meetings,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
