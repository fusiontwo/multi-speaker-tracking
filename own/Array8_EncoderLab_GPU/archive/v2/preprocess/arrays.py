"""Prepare one fixed evaluation session from each local corpus without mixing devices."""

import csv
import io
import json
import wave
import zipfile
from xml.etree import ElementTree

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from tools.paths import DATA_DIR, ROOT

PROJECT = ROOT.parents[1]
SAMPLES = {
    "ami": "ES2004a",
    "notsofar": "MTG_32110",
    "libricss": "OV20_session0",
    "locata": "task6_recording1",
}
CORPUS = {v: k for k, v in SAMPLES.items()}


def coordinates(dataset):
    if dataset == "locata":
        # DICIT channels 3-6 and 9-12, in documentation Table 1 (1-based).
        return np.column_stack(
            ([0.32, 0.16, 0.08, 0.04, -0.04, -0.08, -0.16, -0.32], np.zeros((8, 2)))
        ).astype("f")
    if dataset not in SAMPLES:
        raise ValueError(dataset)
    count, radius = (8, 0.1) if dataset == "ami" else (6, 0.0425)
    # Rockfall ring radius is an approximation, not a manufacturer calibration.
    a = np.arange(count) * 2 * np.pi / count
    ring = radius * np.column_stack((np.cos(a), np.sin(a), np.zeros(count)))
    return (ring if count == 8 else np.vstack((np.zeros(3), ring))).astype("f")


def stack(paths):
    audio = []
    for path in paths:
        rate, x = wavfile.read(path, mmap=True)
        if rate != 16000 or x.dtype != np.int16:
            raise ValueError(path)
        audio.append(x)
    return np.column_stack(audio)


def source(dataset, session=None):
    session = session or SAMPLES[dataset]
    segments = []
    if dataset == "ami":
        src = PROJECT / "ami-test-data/amicorpus"
        paths = [
            (
                src
                if session == "ES2004a"
                else PROJECT / "practice/datasets/ami_meeting_corpus/amicorpus"
            )
            / session
            / "audio"
            / f"{session}.Array1-{i:02}.wav"
            for i in range(1, 9)
        ]
        # Include positive duration lexical words. Merge gaps <= 200 ms within a turn.
        for letter in "ABCD":
            xml = (
                src / "ami_public_manual_1.6.2/words" / f"{session}.{letter}.words.xml"
            )
            for w in ElementTree.parse(xml).iter("w"):
                if (
                    w.get("punc")
                    or "starttime" not in w.attrib
                    or "endtime" not in w.attrib
                ):
                    continue
                lo, hi = float(w.get("starttime")), float(w.get("endtime"))
                if hi <= lo:
                    continue
                if (
                    segments
                    and segments[-1][2] == letter
                    and lo - segments[-1][1] <= 0.2
                ):
                    segments[-1][1] = max(hi, segments[-1][1])
                else:
                    segments.append([lo, hi, letter])
    elif dataset == "libricss":
        base = (
            PROJECT
            / "practice/datasets/libri_css/exp/data-orig/for_release"
            / session.split("_")[0]
        )
        (src,) = base.glob(f"*_{session.split('_')[1]}_actual*")
        paths = [src / "record/raw_recording.wav"]
        with (src / "transcription/meeting_info.txt").open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                segments.append(
                    (float(row["start_time"]), float(row["end_time"]), row["speaker"])
                )
    elif dataset == "notsofar":
        src = (
            ROOT.parent
            / "data/notsofar/raw/benchmark-datasets/eval_set/240825.1_eval_full_with_GT/MTG"
            / session
        )
        paths = [src / "mc_rockfall_0" / f"ch{i}.wav" for i in range(7)]
        for row in json.loads((src / "gt_transcription.json").read_text()):
            segments.append((row["start_time"], row["end_time"], row["speaker_id"]))
    elif dataset == "locata":
        src = PROJECT / "practice/datasets/locata/dev.zip"
        base = "dev/" + session.replace("_", "/") + "/dicit/"
        with zipfile.ZipFile(src) as z:
            rate, x = wavfile.read(io.BytesIO(z.read(base + "audio_array_dicit.wav")))
            if rate != 48000 or x.shape[1] != 15:
                raise ValueError("Unexpected DICIT format")
            for name in sorted(z.namelist()):
                if name.startswith(base + "VAD_dicit_talker"):
                    vad = np.fromstring(
                        z.read(name).split(b"\n", 1)[1], sep=" ", dtype=int
                    )
                    if len(vad) != len(x) or not np.isin(vad, (0, 1)).all():
                        raise ValueError(name)
                    edges = np.flatnonzero(np.diff(np.r_[0, vad, 0])).reshape(-1, 2)
                    for lo, hi in edges / rate:
                        segments.append((lo, hi, name.split("_")[-1][:-4]))
        pcm = resample_poly(x[:, [2, 3, 4, 5, 8, 9, 10, 11]], 1, 3, axis=0)
        return (
            np.clip(np.rint(pcm * 32768), -32768, 32767).astype("<i2"),
            segments,
            [src],
        )
    else:
        raise ValueError(dataset)
    return stack(paths), segments, paths


def prepare(session):
    dataset = CORPUS[session]
    dest = DATA_DIR / dataset
    dest.mkdir(parents=True, exist_ok=True)
    audio = dest / f"{session}_array.wav"
    rttm = dest / f"{session}.rttm"
    meta = dest / f"{session}_info.json"
    if audio.exists() and rttm.exists() and meta.exists():
        with wave.open(str(audio)) as w:
            if w.getnframes() != json.loads(meta.read_text())["frames"]:
                raise ValueError(f"Truncated {audio}")
        return audio
    x, segments, sources = source(dataset)
    if x.shape[1] != len(coordinates(dataset)) or len({q[2] for q in segments}) < 2:
        raise ValueError("Invalid geometry or annotations")
    tmp = audio.with_suffix(".part")
    wavfile.write(tmp, 16000, x)
    tmp.replace(audio)
    rttm.write_text(
        "".join(
            f"SPEAKER {session} 1 {lo:.7f} {hi - lo:.7f} <NA> <NA> {spk} <NA> <NA>\n"
            for lo, hi, spk in sorted(segments)
            if hi > lo
        )
    )
    meta.write_text(
        json.dumps(
            dict(
                sources=list(map(str, sources)),
                frames=len(x),
                xyz_m=coordinates(dataset).tolist(),
            ),
            indent=2,
        )
        + "\n"
    )
    return audio


if __name__ == "__main__":
    for session in CORPUS:
        print(prepare(session), flush=True)
