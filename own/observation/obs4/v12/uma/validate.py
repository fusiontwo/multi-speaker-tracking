"""Offline reference validity checks and source integrity. No model calls."""

from pathlib import Path
import numpy as np
import soundfile as sf
from collections import Counter
import xml.etree.ElementTree as ET
import hashlib, zipfile, json, os, re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = ROOT.parents[2]
BASE = P / "uma16-data-gen/data"
EP = BASE / "N08_2026-12-09/episodes/A1"
PROG = BASE / "programs/Buw001"
ZIP = P / "ICSI/annotations/ICSI_original_transcripts.zip"


def read(p):
    return json.loads(p.read_text())


def save(p, data):
    if p.exists():
        assert p.read_text() == data
    else:
        p.write_text(data)


def SHA(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    assert not os.getenv("CUDA_VISIBLE_DEVICES")
    hashes = hashlib.sha256()
    prog = read(PROG / "program.json")
    files = []
    for t in prog["participants"]:
        p = PROG / (t["id"] + ".flac")
        files.append(p)
        assert (
            sf.info(p).frames == prog["frames"] and sf.info(p).samplerate == prog["fs"]
        )
        for b in sf.blocks(p, blocksize=131072, dtype="int16"):
            hashes.update(b.tobytes())
    assert hashes.hexdigest() == prog["sha256"]
    row = read(HERE / "uma.json")[0]
    stats = read(HERE / "integrity.json")
    with zipfile.ZipFile(ZIP) as z:
        xml = ET.fromstring(z.read("transcripts/Buw001.mrt"))
    censor = []
    labels = {s: [] for s in row["spk"]}
    tags = Counter()
    for segment in xml.find("Transcript").iter("Segment"):
        a = max(0, float(segment.get("StartTime")))
        b = min(2700, float(segment.get("EndTime")))
        if b <= a:
            continue
        if any("censor" in k.get("Description", "").lower() for k in segment.iter()):
            censor.append((a, b))
        pid = segment.get("Participant")
        if pid not in labels:
            continue
        words = bool(re.search("[A-Za-z0-9]", "".join(segment.itertext())))
        if words and segment.get("CloseMic") == "false":
            tags["excluded_not_close_mic"] += 1
            continue
        voice = segment.find("VocalSound") is not None
        tags["lexical" if words else ("vocal" if voice else "other")] += 1
        labels[pid].append((a, b, words, voice))
    assert len(censor) == 9
    ticks = np.arange((row["samples"] + 159) // 160) * 160 + 80
    flags = np.zeros((len(ticks), 8, 3), bool)
    bad = np.zeros(len(ticks), bool)
    for j, s in enumerate(stats["slot_timing"]):
        pid = s["id"]
        assert row["spk"][j] == pid

        def interval(lo, hi):
            return slice(
                *np.searchsorted(ticks, s["start"] + s["rate"] * np.array([lo, hi]))
            )

        for a, b in censor:
            bad[interval(a, b)] = 1
        for a, b, words, voice in labels[pid]:
            flags[interval(a, b), j, :] |= [True, words, words or voice]
    out = dict(
        censored_ranges_program_s=sorted(set(censor)),
        excluded_frames=int(bad.sum()),
        segment_type=dict(tags),
        references={},
    )
    for j, name in enumerate(["ref", "lexical", "vocal"]):
        with np.load(HERE / ((name if j < 2 else "ref") + ".npz")) as z:
            if j < 2:
                assert np.array_equal(z["y"], flags[z["mask"], :, j])
            mask = z["mask"] & ~bad
            y = flags[mask, :, j]
        path = HERE / (name + "_valid.npz")
        if path.exists():
            with np.load(path) as z:
                assert np.array_equal(z["mask"], mask) and np.array_equal(z["y"], y)
        else:
            np.savez_compressed(path, mask=mask, y=y)
        out["references"][name] = dict(
            scored_frames=len(y),
            speaker_s=y.sum() / 100,
            overlap_s=(y.sum(1) > 1).sum() / 100,
            count=np.bincount(y.sum(1)).tolist(),
        )
    print(out, flush=True)
    save(HERE / "validity.json", json.dumps(out, indent=2) + "\n")
    files.extend(
        [
            EP / "qc.json",
            EP / "episode.json",
            EP / "uma16.log",
            EP.parents[1] / "probe-1/probe.json",
            PROG / "program.json",
            BASE / "programs/Bmr031/program.json",
            ZIP,
            ROOT / "inference/physical.py",
        ]
    )
    files.extend(map(Path, row["paths"]))
    files.extend(
        HERE / p
        for p in [
            "decode.py",
            "reference.py",
            "validate.py",
            "mic0.wav",
            "ref.npz",
            "lexical.npz",
            "lexical_valid.npz",
            "ref_valid.npz",
            "vocal_valid.npz",
            "uma.json",
            "integrity.json",
            "validity.json",
        ]
    )
    save(HERE / "SHA256SUMS", "".join(f"{SHA(p)}  {p}\n" for p in files))


if __name__ == "__main__":
    main()
