"""Supplemental WOLF scoring. Keep the frozen full-recording cohort unchanged."""

import argparse
import json
import os
import tarfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt
from scipy.stats import rankdata

from tools.evaluate import der
from .data import ROOT, RUN, save, sha, stats
from .names import NAMES
from .score import evaluate

SESSION = "wolf_6"
TARGET = RUN / "wolf_6_reference"
ARCHIVE_SHA = "13e610a02a119785b5fc1af7bb9112562fb9cd94b5c403a765ee01e5cd1c96d8"
HEADSETS = "BCDEFGIJ"
# Absolute 10 ms frame indices. The nominal minute is used for a sensitivity check.
MINUTE, END = 26000, 32000
CHUNKS = (END + 23) // 24


def reference(archive):
    """Read only the eight pinned MLF streams, retaining simultaneous speakers."""
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError(
            "Unexpected WOLF annotation release. Verify the session and clock."
        )
    ref = np.zeros((END, len(HEADSETS)), dtype=bool)
    with tarfile.open(archive) as tar:
        for i, speaker in enumerate(HEADSETS):
            stem = f"{SESSION}_{speaker}"
            with tar.extractfile(f"Annotation/refseg_{SESSION}/{stem}.mlf") as f:
                lines = f.read().decode().splitlines()
            if lines[:2] != ["#!MLF!#", f'"*/{stem}.lab"'] or lines[-1] != ".":
                raise ValueError(stem)
            for row in lines[2:-1]:
                start, end, tag = row.split()
                # 100 ns -> 10 ms, no rounding of off-grid annotation boundaries.
                a, b = int(start), int(end)
                if a % 100000 or b % 100000 or not 0 <= a < b <= END * 100000:
                    raise ValueError(row)
                if tag == "speech":
                    ref[a // 100000 : b // 100000, i] = True
                elif tag != "sil":
                    raise ValueError(row)
    frames = np.flatnonzero(ref.any(1))
    if not ref.any(0).all() or (frames[0], frames[-1] + 1) != (27198, END):
        raise ValueError("Unexpected manual speech support")
    return ref


def energy(path):
    """Per-frame signal power, normalized using only the preceding audio."""
    with wave.open(str(path)) as f:
        if f.getparams()[:3] != (1, 2, 48000) or f.getnframes() < 400 * 48000:
            raise ValueError(path)
        samples = np.frombuffer(f.readframes(400 * 48000), dtype="<i2")
    x = sosfilt(butter(2, 80, fs=48000, btype="highpass", output="sos"), samples)
    db = 10 * np.log10(np.mean(x.reshape(-1, 480) ** 2, axis=1) + 1e-12)
    return db - np.percentile(db[:MINUTE], 97)


def check_clock(ref, audio):
    # Compare the raw MLF clock and the alternative minute at 340–400 s.
    # Never choose a clock or crop based on model scores.
    power = np.array(
        [energy(audio / f"{SESSION}_{s}.wav") for s in [*HEADSETS, "radiomic"]]
    )
    auc = []
    for offset in (0, 8000):
        window = power[:, MINUTE + offset : END + offset]
        values = []
        for i, positive in enumerate(ref[MINUTE:END].T):
            margin = window[i] - np.delete(window, i, axis=0).max(0)
            n = int(positive.sum())
            u = rankdata(margin)[positive].sum() - n * (n + 1) / 2
            values.append(u / (n * (len(positive) - n)))
        auc.append(values)
    for split in (0, 1):
        raw, shifted = np.mean(np.array(auc)[:, split::2], axis=1)
        if raw < 0.70 or raw - shifted < 0.10:
            raise ValueError("Headset clock check failed. Do not publish WOLF metrics.")
    return np.mean(auc, axis=1)


def score_window(ref, tracks, start, stop):
    if not 0 <= start < stop <= len(ref) or set(tracks) != set(NAMES):
        raise ValueError("Invalid evaluation window or missing system")
    r = ref[start:stop]
    if not r.any(0).all():
        raise ValueError("Inactive reference ID")
    scores = []
    for name in NAMES:
        h = tracks[name][start:stop]
        if h.dtype != np.bool_ or len(h) != len(r):
            raise ValueError(f"Invalid frame coverage for {name}")
        metrics = evaluate(r, h)[0]
        # Cross-check the run-based scorer with the independent matrix scorer.
        errors, denominator = der(r.T.astype(np.int32), h)
        np.testing.assert_allclose(
            100 * errors / denominator,
            [metrics[k] for k in ("miss", "fa", "confusion")],
        )
        scores.append(
            dict(
                session=SESSION,
                system=name,
                uem_start=start / 100,
                uem_end=stop / 100,
                **metrics,
            )
        )
    return scores


def infer():
    os.environ.update(ARRAY8_UNPACED="1", ARRAY8_SAVE_FEATURES="0")
    import main

    main.require_cuda()
    main.LIMIT_SECONDS = CHUNKS * 0.24
    main.run("wolf", SESSION, target=TARGET)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--infer", action="store_true", help="Run array inference before scoring"
    )
    args = parser.parse_args()
    archive = Path(
        os.getenv("WOLF_ANNOTATION", Path.home() / "Downloads/Annotation.tar.gz")
    )
    audio = (
        Path(os.getenv("WOLF_ROOT", ROOT.parents[1] / "wolf-dataset"))
        / SESSION
        / "audio"
    )
    ref = reference(archive)
    raw, shifted = check_clock(ref, audio)
    start = int(np.flatnonzero(ref.any(1))[0])
    if args.infer:
        infer()
    meta = json.loads((TARGET / "run.json").read_text())
    wav = ROOT / "data/wolf/wolf_6_array.wav"
    if (
        meta["dataset"] != "wolf"
        or Path(meta["input"]).name != wav.name
        or meta["sha256"] != sha(wav)
        or meta["protocol"] != "three_models_v3"
        or meta["start_s"] != 0
        or meta["chunk_s"] != 0.24
        or meta["chunks"] != CHUNKS
        or len(meta["xyz_m"]) != 8
    ):
        raise ValueError("Expected the continuous wolf_6 array prefix from time zero")
    path = TARGET / "activity.npz"
    with np.load(path) as activity:
        tracks = dict(activity)
    if any(len(t) != CHUNKS * 24 for t in tracks.values()):
        raise ValueError("Incomplete stream")
    rows = score_window(ref, tracks, start, END)
    sensitivity = score_window(ref, tracks, MINUTE, END)
    record = dict(
        session=SESSION,
        dataset="wolf",
        subset="supplement",
        role="supplement",
        mode="Live",
        array="Central",
        channels=8,
        annotation="Manual MLF",
        uem_start=start / 100,
        uem_end=END / 100,
        duration_s=(END - start) / 100,
        processed_s=CHUNKS * 24 / 100,
        chunks=CHUNKS,
        input_sha256=meta["sha256"],
        annotation_sha256=ARCHIVE_SHA,
        activity_sha256=sha(path),
        clock_auc_raw=raw,
        clock_auc_plus80=shifted,
        **stats(ref[start:END]),
    )
    save("supplement_recordings", [record])
    save("supplement_scores", rows)
    save("supplement_sensitivity", sensitivity)
    print(f"MLF clock AUC {raw:.4f} vs +80 s {shifted:.4f}")
    for row in rows:
        print(
            f"{SESSION} [{start / 100}, {END / 100}) {row['system']} "
            f"DER {row['der']:.2f}% JER {row['jer']:.2f}%"
        )


if __name__ == "__main__":
    main()
