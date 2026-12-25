"""Recording lineage, primary vs alternate labels and reproducibility checks."""

import os
import hashlib
import json
import csv
import wave
import io
import zipfile
import subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from preprocess import arrays, input_data
from tools.analyze_phase import read, RUN
from tools.paths import ROOT
from .score import edges, pct, switches, returns

M = json.loads((ROOT / "review/manifest.json").read_text())
OUT = ROOT / "logs/review_v2"
A = RUN / "analysis"
D = OUT / ("public_analysis" if os.getenv("ARRAY8_PUBLIC") else "analysis")
D.mkdir(exist_ok=True, parents=True)
SOURCES = {
    "mtsd": (
        "Multi-Talker-SD",
        "RIR synthesis",
        "array_2 linear",
        "test",
        "1-8",
        "Config spacing, orientation assumed",
        "Released RTTM",
        "https://huggingface.co/datasets/yihao005/Multi-Talker-SD",
    ),
    "ami": (
        "AMI",
        "Live",
        "Array1",
        "AMI",
        "01-08",
        "Documented ring, azimuth assumed",
        "Words + 200 ms",
        "https://groups.inf.ed.ac.uk/ami/corpus/meetingrooms.shtml",
    ),
    "notsofar": (
        "NOTSOFAR-1",
        "Live",
        "Rockfall 0",
        "eval 240825.1",
        "0-6",
        "Approx. center plus 42.5 mm ring",
        "Utterances",
        "https://github.com/microsoft/NOTSOFAR1-Challenge",
    ),
    "libricss": (
        "LibriCSS",
        "Replay",
        "Circular",
        "release",
        "1-7",
        "Documented 42.5 mm ring, center first assumed",
        "Meeting info",
        "https://github.com/chenzhuo1011/libri_css",
    ),
    "locata": (
        "LOCATA",
        "Live, moving",
        "DICIT",
        "dev task 6",
        "3-6 + 9-12",
        "Documentation Table 1",
        "Array VAD",
        "https://www.locata.lms.tf.fau.de/tasks/",
    ),
    "wolf": (
        "WOLF",
        "Live",
        "Central",
        "wolf_4",
        "1-8",
        "Approx. ring 100 mm, seat rotation estimated",
        "None",
        "https://zenodo.org/records/4633635",
    ),
}
B = defaultdict(list)


def save(name, rows, path=D):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (path / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def metadata(s, c, d, base):
    corpus, kind, arr, split, order, geo, ann, url = SOURCES[c]
    if c == "ami":
        split = "AMI " + ("test" if base else "train") + " (repo split)"
    if c == "libricss":
        split = "release " + s.split("_")[1]
    meta = json.loads((d / "run.json").read_text())
    n = meta["chunks"]
    ch = len(meta["xyz_m"])
    assert (
        meta["dataset"] == c
        and meta["chunk_s"] == 0.24
        and meta["start_s"] == 0
        and not meta["paced"]
    )
    assert meta["spatial"] == "PhaseCoder dense_2 ReLU, original MPE, no GCC"
    assert (
        meta["acoustic"] == "block 15 last 3 tokens, trailing input, cache off"
        and meta["context"] == "final norm last 3 tokens, cache 64/24/12"
    )
    xyz = input_data.geometry(s) if base else arrays.coordinates(c)
    assert np.allclose(meta["xyz_m"], xyz)
    data = ROOT / "data" / c
    rttm = (data if base else d) / (s + ".rttm")
    ctrl = RUN / "controls" / (s + ".npz") if base else d / "controls.npz"
    src = Path(meta["input"])
    frames = None
    if not src.is_file() and base:
        src = data / src.name
    if base:
        entry = next(q for q in read(A / "sessions.csv") if q["session"] == s)
        assert entry["input_sha256"] == meta["sha256"] and int(entry["chunks"]) == n
        assert entry["control_sha256"] == sha(ctrl)
        if c != "wolf":
            assert sha(rttm) == entry["rttm_sha256"]
        for q in read(A / "transcripts.csv"):
            if q["session"] == s:
                assert sha(RUN / q["file"]) == q["sha256"]
        if src.is_file():
            assert sha(src) == meta["sha256"]
            with wave.open(str(src)) as w:
                assert w.getframerate() == 16000 and w.getnchannels() == ch
                frames = w.getnframes()
        info = json.loads((data / (s + "_info.json")).read_text())
        if not frames:
            frames = info.get(
                "frames",
                (input_data.SESSIONS[s][0] - 44) // 16
                if c == "mtsd"
                else int(n * 0.24 * 16000),
            )
        origin = info.get("sources", [str(src)])
    else:
        origin = json.loads((d / "sources.json").read_text())
        x, segments, sources = arrays.source(c, s)
        frames = len(x)
        buf = io.BytesIO()
        wavfile.write(buf, 16000, x)
        assert hashlib.sha256(buf.getbuffer()).hexdigest() == meta["sha256"]
        del x, buf
    assert frames // 3840 == n
    raw = frames / 16000
    if c == "wolf":
        raw = info["source_channels_in_order"][0]["frames"] / 48000
    if c == "locata" and Path(origin[0]).is_file():
        with zipfile.ZipFile(origin[0]) as z:
            name = "dev/" + s.replace("_", "/") + "/dicit/audio_array_dicit.wav"
            hz, pcm = wavfile.read(io.BytesIO(z.read(name)))
            raw = len(pcm) / hz
    for p in [
        d / "run.json",
        d / "words.csv",
        d / "native/words.csv",
        d / "activity.npz",
        d / "representations.npz",
        ctrl,
        rttm,
        d / "times.npz",
        d / "gpu.log",
        d / "sources.json",
        *d.glob("*_log.csv"),
        d / "native/context_log.csv",
    ]:
        if not p.exists() or c == "wolf":
            continue
        digest = sha(p)
        check = "new"
        if base:
            repo = Path("own/Array8_EncoderLab_GPU") / p.relative_to(ROOT)
            old = subprocess.run(
                ["git", "rev-parse", "--verify", M["base"] + ":" + str(repo)],
                capture_output=True,
                text=True,
            )
            if not old.returncode:
                assert (
                    old.stdout.strip()
                    == subprocess.check_output(
                        ["git", "hash-object", str(p)], text=True
                    ).strip()
                )
                check = "base commit blob verified"
        B["hashes"].append(
            dict(session=s, path=str(p.relative_to(ROOT)), sha256=digest, check=check)
        )
    seconds = n * 24 / 100
    details = dict(
        corpus=corpus,
        mode=kind,
        split=split,
        array=arr,
        channels=ch,
        total_channels=15 if c == "locata" else ch,
        channel_order=order,
        geometry_source=geo,
        coordinates_m=json.dumps(meta["xyz_m"]),
        source_hz=48000 if c in ("wolf", "locata") else 16000,
        input_hz=16000,
        original_s=raw,
        prepared_s=frames / 16000,
        start_s=0,
        end_s=seconds,
        uem_start=0 if c != "wolf" else None,
        uem_end=seconds if c != "wolf" else None,
        dropped_samples=frames - n * 3840,
        dropped_s=(frames - n * 3840) / 16000,
        padded_s=0,
        annotation=ann,
        url=url,
        input_sha256=meta["sha256"],
        audio_check="verified" if not base or src.exists() else "manifest only",
        origin=json.dumps(origin),
        chunks=n,
        device=meta["device"],
        torch=meta["torch"],
        resets=len(meta["context_reset_after_chunks"]),
        resets_per_min=len(meta["context_reset_after_chunks"]) * 60 / seconds,
        ge_8ch=ch >= 8,
        ge_60min=seconds >= 3600,
        movement="talkers + array"
        if c == "locata"
        else "simulated host"
        if c == "mtsd"
        else "not verified",
    )
    details["rir"] = (
        "simulated (release code revision unverified)" if c == "mtsd" else "N/A"
    )
    details["annotation_rule"] = {
        "ami": "positive duration lexical, <=0.2 s gap per speaker",
        "notsofar": "gt_transcription start/end",
        "libricss": "meeting_info start/end",
        "wolf": "unavailable",
        "locata": "positive 48 kHz DICIT VAD runs",
        "mtsd": "released test RTTM",
    }[c]
    return details, meta, ctrl, rttm


def stats(r):
    count = r.sum(1)
    talk = (count > 0).sum()
    return dict(
        ref_ids=r.shape[1],
        speech_s=talk / 100,
        speaker_s=count.sum() / 100,
        single_s=(count == 1).sum() / 100,
        overlap_s=(count > 1).sum() / 100,
        silence_s=(count == 0).sum() / 100,
        overlap_pct=pct((count > 1).sum(), talk),
        floor_pct=pct(count.sum() - talk, count.sum()),
        max_speaker_share_pct=pct(r.sum(0).max(), count.sum()),
        switches=len(switches(r)),
        returns=sum(len(returns(col)) for col in r.T),
        ge_9spk=r.shape[1] >= 9,
    )


def speaker_stats(r, names):
    for name, col in zip(names, r.T):
        spans = edges(col)
        lengths = (spans[:, 1] - spans[:, 0]) / 100
        p, m, q = np.percentile(lengths, [10, 50, 90])
        yield dict(
            speaker=name,
            speech_s=col.sum() / 100,
            share_pct=pct(col.sum(), r.sum()),
            runs=len(spans),
            p10_s=p,
            median_s=m,
            p90_s=q,
            returns=len(returns(col)),
        )


def word_mask(rows, r, names):
    grid = (np.arange(len(r)) + 0.5) / 100
    labels = np.zeros_like(r)
    for a, b, id, _ in rows:
        x, y = np.searchsorted(grid, [a, b])
        labels[x:y, names.index(id)] = True
    return labels[:, labels.any(0)]
