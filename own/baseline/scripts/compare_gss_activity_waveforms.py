"""Compare GSS waveforms while holding the source, diarization and beamformer fixed."""
import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf

from common.file_hash import sha256_file
from scripts.compare_libricss_beamformers import signals


def pcm_digest(path):
    pcm, _ = sf.read(path, dtype="float32")
    return hashlib.sha256(pcm.astype("<f4", copy=False).tobytes()).hexdigest()


def compare(original, revised, framing, sessions):
    audit = json.loads(framing.read_text())
    roster = audit["meetings"]
    if len(roster) != 60 or (sessions and set(sessions) - roster.keys()):
        raise ValueError("Unexpected registered activity roster")
    selected = sorted(sessions or roster)
    if len(selected) != len(set(selected)):
        raise ValueError("Repeated meeting")
    meetings = {}
    counts = ("old_segments", "new_segments", "same_start", "same_start_and_length", "identical_aligned_pcm")
    for sid in selected:
        detail = roster[sid]
        inputs = [detail["source_audio_sha256"], detail["mask_sha256"]]
        before, before_receipt = signals(original, sid, "segment", inputs)
        after, after_receipt = signals(revised, sid, "segment", inputs)
        for folder, expected in [(original, "center"), (revised, "upstream-majority")]:
            receipt = json.loads((folder / sid / "receipt.json").read_text())
            if receipt.get("activity_framing", "center") != expected:
                raise ValueError(f"Different frame convention at {folder / sid}")

        common_starts = before.keys() & after.keys()
        aligned = []
        for speaker, start in sorted(common_starts):
            old_wave, old_length, _ = before[speaker, start]
            new_wave, new_length, _ = after[speaker, start]
            if old_length == new_length:
                aligned.append(dict(speaker=speaker, start_sample=start, samples=old_length,
                                    pcm_sha256=[pcm_digest(old_wave), pcm_digest(new_wave)]))
        meetings[sid] = dict(
            old_segments=len(before), new_segments=len(after), same_start=len(common_starts),
            same_start_and_length=len(aligned),
            identical_aligned_pcm=sum(row["pcm_sha256"][0] == row["pcm_sha256"][1] for row in aligned),
            aligned=aligned, source_audio_sha256=inputs[0], mask_sha256=inputs[1],
            separation_receipt_sha256=[before_receipt, after_receipt],
        )

    return dict(expected=60, recordings=len(meetings), complete=len(meetings) == 60,
                framing_receipt_sha256=sha256_file(framing),
                totals={key: sum(row[key] for row in meetings.values()) for key in counts}, meetings=meetings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "revised", "framing", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--session", action="append")
    args = parser.parse_args()
    result = compare(args.original, args.revised, args.framing, args.session)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(result["recordings"], result["totals"])
