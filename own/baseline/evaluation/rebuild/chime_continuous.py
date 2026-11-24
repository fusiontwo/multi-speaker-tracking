"""Inspect corrected CHiME-6 device clocks and prepare paired room and transition excerpts."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

import numpy as np
import soundfile as sf
from evaluation.rebuild.additional_data import clock

SR = 16000
SESSIONS = ("S02", "S09")


def select(rows):
    turns = sorted(
        (
            dict(
                start=clock(r["start_time"]),
                end=clock(r["end_time"]),
                speaker=r["speaker"],
                room=r["location"],
            )
            for r in rows
        ),
        key=lambda r: r["start"],
    )
    last = int(max(r["end"] for r in turns))
    labels = []
    for start in range(0, last - 60, 60):
        rooms = Counter()
        for r in turns:
            lo = max(start, r["start"])
            hi = min(start + 60, r["end"])
            if hi > lo:
                rooms[r["room"]] += hi - lo
        labels.append(rooms.most_common(1)[0][0] if rooms else None)
    blocks = []
    for i, room in enumerate(labels):
        if blocks and blocks[-1][0] == room:
            blocks[-1][2] = (i + 1) * 60
        else:
            blocks.append([room, i * 60, (i + 1) * 60])
    keep = [
        max((b for b in blocks if b[0] == room), key=lambda b: b[2] - b[1])
        for room in ["kitchen", "dining", "living"]
    ]
    keep.sort(key=lambda b: b[1])
    windows = {b[0]: int((b[1] + b[2]) / 2) - 90 for b in keep}
    for a, b in zip(keep, keep[1:]):
        windows[a[0] + "_to_" + b[0]] = b[1] - 90
    anchors = []
    for t in range(60, last, 120):
        options = [
            r
            for r in turns
            if t - 60 <= r["start"] < t + 60 and r["end"] - r["start"] >= 1
        ]
        for r in sorted(options, key=lambda x: abs((x["start"] + x["end"]) / 2 - t)):
            mid = (r["start"] + r["end"]) / 2
            if not any(
                x["speaker"] != r["speaker"]
                and x["start"] < mid + 0.35
                and x["end"] > mid - 0.35
                for x in turns
            ):
                anchors.append(
                    dict(start=mid - 0.3, speaker=r["speaker"], room=r["room"])
                )
                break
    return turns, windows, anchors


def sync_pair(x, y):
    # One event, positive lag means y is delayed relative to x.
    window = np.hanning(len(x))
    x = np.fft.rfft((x - x.mean()) * window, n=32768)
    y = np.fft.rfft((y - y.mean()) * window, n=32768)
    cross = y * x.conj()
    corr = np.fft.irfft(cross / np.maximum(abs(cross), 1e-9), n=32768)
    lag = np.arange(-800, 801)
    peaks = np.abs(corr[lag])
    i = int(peaks.argmax())
    return dict(
        lag_samples=int(lag[i]),
        peak_to_median=float(peaks[i] / max(np.median(peaks), 1e-8)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out", "receipt"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    archive = a.root / "CHiME6_dev.tar.gz"
    with archive.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "81d60c0778e0493f29187754cb84c8eb18d006e959d3d1fd066f773af33b556c"
        ):
            raise ValueError("Wrong development archive")
    schedule = {}
    with tarfile.open(a.root / "CHiME6_transcriptions.tar.gz") as tr:
        for sid in SESSIONS:
            entry = next(r for r in tr if r.name.endswith("/dev/" + sid + ".json"))
            schedule[sid] = select(json.load(tr.extractfile(entry)))
    headers = defaultdict(dict)
    signals = defaultdict(dict)
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = Path(member.name).name
            match = re.fullmatch(r"(S02|S09)_(U\d\d\.CH[1-4]|P\d\d)\.wav", name)
            if not member.isfile() or not match:
                continue
            sid, device = match.groups()
            rows, windows, anchors = schedule[sid]
            with tempfile.TemporaryFile() as tmp:
                shutil.copyfileobj(tar.extractfile(member), tmp, 2**20)
                tmp.seek(0)
                with sf.SoundFile(tmp) as source:
                    if source.samplerate != SR:
                        raise ValueError(name)
                    headers[sid][device] = dict(
                        frames=len(source), channels=source.channels
                    )
                    if device.endswith(".CH1") or device.startswith("P"):
                        samples = []
                        for point in anchors:
                            source.seek(int(round(point["start"] * SR)))
                            wave = source.read(
                                round(0.6 * SR), always_2d=True, dtype="float32"
                            )
                            samples.append(wave[:, 0].copy())
                        signals[sid][device] = samples
                    if device.endswith(".CH1"):
                        for label, start in windows.items():
                            key = sid + "_" + device.split(".")[0] + "_" + label
                            source.seek(start * SR)
                            audio = source.read(180 * SR, dtype="int16")
                            if len(audio) != 180 * SR:
                                raise ValueError(key)
                            sf.write(
                                a.out / (key + ".wav"), audio, SR, subtype="PCM_16"
                            )
                            segments = [
                                dict(
                                    start=max(0, r["start"] - start),
                                    end=min(180, r["end"] - start),
                                    speaker=r["speaker"],
                                )
                                for r in rows
                                if r["start"] < start + 180 and r["end"] > start
                            ]
                            (a.out / (key + ".json")).write_text(
                                json.dumps(
                                    dict(
                                        session=sid,
                                        device=device,
                                        location=label,
                                        start=start,
                                        duration=180,
                                        reference=segments,
                                        uem=[[0, 180]],
                                    )
                                )
                            )
    report = {}
    for sid in SESSIONS:
        _, win, anchors = schedule[sid]
        sig = signals[sid]
        pairs = []
        for i, a0 in enumerate(anchors):
            device = a0["speaker"]
            if device not in sig:
                continue
            for unit in sorted(k for k in sig if k.endswith(".CH1")):
                pairs.append(
                    a0 | dict(array=unit) | sync_pair(sig[device][i], sig[unit][i])
                )
        report[sid] = dict(
            headers=headers[sid], window_starts=win, anchors=len(anchors), gcc=pairs
        )
    a.receipt.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
