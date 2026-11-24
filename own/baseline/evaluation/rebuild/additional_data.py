"""Verify original clip hashes and prepare CHiME and AISHELL transfer inputs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tarfile
import numpy as np
import soundfile as sf
from evaluation.intervals import merge


def clock(value):
    h, m, s = value.split(":")
    return 3600 * int(h) + 60 * int(m) + float(s)


def chime(root, out):
    receipt = json.loads((root / "S02/receipt.json").read_text())
    starts = receipt["starts_seconds"]
    span = receipt["duration_seconds"]
    rows = []
    with tarfile.open(root / "CHiME6_transcriptions.tar.gz") as tar:
        name = next(n for n in tar.getnames() if n.endswith("/dev/S02.json"))
        turns = json.load(tar.extractfile(name))
    for r in receipt["members"]:
        for start in starts:
            path = root / "S02" / str(start) / Path(r["member"]).name
            info = sf.info(path)
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest()
                == r["clip_sha256"][str(start)]
                and info.frames == 16000 * span
                and info.channels == r["channels"]
            )
    for start in starts:
        gt = [
            dict(
                start=max(0, clock(u["start_time"]) - start),
                end=min(span, clock(u["end_time"]) - start),
                speaker=u["speaker"],
                location=u.get("location"),
            )
            for u in turns
            if clock(u["end_time"]) > start and clock(u["start_time"]) < start + span
        ]
        dirs = root / "S02" / str(start)
        groups = {}
        for mic in sorted(dirs.glob("S02_U*.CH1.wav")):
            unit = mic.name.split(".")[0]
            sid = f"{unit}_{start}"
            (out / (sid + ".wav")).symlink_to(mic.resolve())
            arrays = sorted(dirs.glob(unit + ".CH*.wav"))
            assert len(arrays) == 4
            channels = np.column_stack([sf.read(f, dtype="float32")[0] for f in arrays])
            lags = []
            for l in (10, 50, 90):
                x = channels[l * 16000 : (l + 1) * 16000, :]
                cross = np.fft.rfft(x[:, 0]) * np.fft.rfft(x[:, 1]).conj()
                co = np.fft.irfft(cross / np.maximum(1e-12, abs(cross)))
                index = np.arange(-64, 65)
                lags.append(int(index[np.argmax(np.abs(co[index]))]))
            groups[unit] = lags
            (out / (sid + ".json")).write_text(
                json.dumps(dict(reference=gt, uem=[[0, span]], duration=span))
            )
        rows.append(
            dict(
                start=start,
                span=span,
                rooms=dict(Counter(r["location"] for r in gt)),
                arrays=list(groups),
                within_array_ch1_ch2_gcc_lags_samples=groups,
                reference_segments=len(gt),
            )
        )
    return dict(
        sha256=receipt["sha256"],
        checked_files=len(receipt["members"]) * len(starts),
        windows=rows,
    )


def read_textgrid(path):
    tiers = re.split(
        r"\n\s*item \[\d+\]:",
        path.read_text(),
    )
    segments = []
    for tier in tiers[1:]:
        speaker = re.search(r'name = "([^"]+)"', tier).group(1)
        for l, h, t in re.findall(
            r'intervals \[\d+\]:\s+xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"\n]*)"',
            tier,
        ):
            if t.strip():
                segments.append(
                    dict(start=float(l), end=float(h), text=t, speaker=speaker)
                )
    return segments


def aishell(root, out):
    files = sorted((root / "test/wav").glob("*.flac"))
    assert len(files) == 20
    rows = []
    for f in files:
        segments = read_textgrid(root / "test/TextGrid" / (f.stem + ".TextGrid"))
        occupied = merge([(s["start"], s["end"]) for s in segments])
        bounds = [0] + [
            (b + c) / 2
            for (_, b), (c, _) in zip(occupied, occupied[1:])
            if 0.05 < c - b and c < 240
        ]
        pairs = [(a, b) for a in bounds for b in bounds if 20 <= b - a <= 40]
        if not pairs:
            raise ValueError("No whole-utterance crop " + f.stem)
        start, end = min(pairs, key=lambda x: abs(x[0] - 60) + abs(x[1] - 90))
        x, sr = sf.read(
            f,
            start=round(16000 * start),
            stop=round(16000 * end),
            always_2d=True,
            dtype="int16",
        )
        assert x.shape[1] == 8 and sr == 16000
        sf.write(out / (f.stem + ".wav"), x[:, 0], sr, subtype="PCM_16")
        gt = [
            dict(
                start=s["start"] - start,
                end=s["end"] - start,
                speaker=s["speaker"],
                text=s["text"],
            )
            for s in segments
            if start <= s["start"] and s["end"] <= end
        ]
        row = dict(
            session=f.stem,
            reference=gt,
            uem=[[0, len(x) / sr]],
            duration=len(x) / sr,
            crop=[start, end],
        )
        (out / (f.stem + ".json")).write_text(json.dumps(row, ensure_ascii=False))
        rows.append(
            dict(
                session=f.stem,
                start=start,
                end=end,
                turns=len(gt),
                speakers=len({r["speaker"] for r in gt}),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["chime", "aishell"])
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("receipt", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    result = (chime if a.kind == "chime" else aishell)(a.source, a.out)
    a.receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
