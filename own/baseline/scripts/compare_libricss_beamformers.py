"""Compare two complete LibriCSS GSS waveform sets at identical estimated activity and input."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from common.file_hash import sha256_file


def signals(folder, sid, beamformer, stamps):
    path = folder/sid/"receipt.json"
    detail = json.loads(path.read_text())
    if (detail["session"] != sid or detail.get("initialization", "time") != "time"
            or detail.get("beamformer", "segment") != beamformer
            or [detail["audio_sha256"], detail["mask_sha256"]] != stamps):
        raise ValueError(f"Different input, diarization or beamforming protocol in {sid}")
    clips = {}
    for row in detail["segments"]:
        key = (row["speaker"], round(row["start"]*16000))
        wave = path.parent/row["file"]
        if key in clips or wave.name != row["file"] or sha256_file(wave) != row["sha256"]:
            raise ValueError(f"Duplicate segment or wrong waveform at {wave}")
        info = sf.info(wave)
        if info.samplerate != 16000 or info.channels != 1 or info.frames < 1:
            raise ValueError(f"Unexpected recording format at {wave}")
        clips[key] = (wave, info.frames, row["sha256"])
    if {r[0].name for r in clips.values()} != {p.name for p in path.parent.glob("*.wav")}:
        raise ValueError("Unregistered waveforms")
    return clips, sha256_file(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "rttms", "segment", "switching", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    sessions = {r["session"]:r for r in map(json.loads,args.manifest.read_text().splitlines()) if r["dataset"] == "libricss"}
    expected = json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"]
    if len(sessions) != 60 or set(sessions) != set(expected):
        raise ValueError("Incomplete LibriCSS source roster")
    rows = {}
    for sid, r in sorted(sessions.items()):
        stamps = [sha256_file(r["recordings"][0]["audio_paths"][0]),
                  sha256_file(args.rttms/sid/"diarization_estimates_mm_libricss.rttm")]
        a, a_hash = signals(args.segment, sid, "segment", stamps)
        b, b_hash = signals(args.switching, sid, "switching", stamps)
        shared = a.keys() & b.keys()
        aligned = [k for k in shared if a[k][1] == b[k][1]]
        equal = 0
        dot = square_a = square_b = 0.
        for key in aligned:
            x, _ = sf.read(a[key][0])
            y, _ = sf.read(b[key][0])
            equal += int(np.array_equal(x,y))
            dot += float(x@ y)
            square_a += float(x@ x)
            square_b += float(y@ y)
        rows[sid] = dict(segment_clips=len(a), switching_clips=len(b), same_speaker_start=len(shared),
            same_speaker_start_length=len(aligned), identical_pcm=equal, aligned_samples=sum(a[k][1] for k in aligned),
            aligned_cosine=dot/(square_a*square_b)**.5 if square_a*square_b else None,
            segment_receipt_sha256=a_hash, switching_receipt_sha256=b_hash,
            observation_sha256=stamps[0], estimated_activity_sha256=stamps[1])
    keys = ("segment_clips","switching_clips","same_speaker_start","same_speaker_start_length","identical_pcm","aligned_samples")
    result = dict(recordings=len(rows), totals={k:sum(r[k] for r in rows.values()) for k in keys}, sessions=rows,
        scope="Full acoustic outputs; compare both beamformers at fixed time-only initialization. Waveform agreement has no clean-speech target or ASR reference.")
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
