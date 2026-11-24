"""Evaluate the previously frozen signed azimuth decoder on new LOCATA task-3 audio."""

import argparse
import json
from pathlib import Path
import numpy as np
from baselines.phasecoder.extractor import PhaseCoderExtractor
from evaluation.io import digest
from evaluation.locata import load_recording
from evaluation.phasecoder_transfer import common_gain, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    listing = json.loads((args.corpus / "eval_archive_listing.json").read_text())
    files = sorted(
        x["name"]
        for x in listing
        if x["name"].startswith("eval/task3/")
        and x["name"].endswith("/benchmark2/audio_array_benchmark2.wav")
    )
    if len(files) != 5 or args.output.exists():
        raise ValueError("Expected all five new recordings and a fresh result path")
    model = PhaseCoderExtractor()
    records = {}
    errors = []
    for file in files:
        path = args.corpus / file
        windows, xyz, frames, _ = load_recording(
            path.parent, list(range(8)), track_array_pose=True
        )
        gain, _ = common_gain(windows, 0.9)
        result = model.extract(
            (windows * gain).reshape(-1, 8), 16000, xyz, batch_size=8
        )
        bins = np.argmax(result["azimuth"], axis=1)
        rows = [
            score(dict(frame, azimuth_bin=int(k)))
            for frame, k in zip(frames, bins, strict=True)
        ]
        current = [r["nearest_error_degrees"] for r in rows if r["active_source_count"]]
        errors.extend(current)
        records[file] = dict(
            sha256=digest(path),
            gain=gain,
            bins=bins.tolist(),
            active_frames=len(current),
            hits=sum(e is not None and e <= 10 for e in current),
        )
    finite = [e for e in errors if e is not None]
    report = dict(
        protocol=digest("docs/reproduction/phasecoder_holdout.json"),
        files=records,
        active_frames=len(errors),
        abstained=len(errors) - len(finite),
        conditional_MAE_degrees=float(np.mean(finite)) if finite else None,
        accuracy_at_10=sum(e <= 10 for e in finite) / len(errors),
    )
    args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
