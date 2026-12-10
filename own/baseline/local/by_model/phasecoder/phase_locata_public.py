"""Evaluate released PhaseCoder on the original LOCATA static recordings and tracking annotations."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_replay as replay  # noqa: E402
from phase_rsl_public import CHECKPOINT, RELEASE, digest_roster, load_release, predict_directions  # noqa: E402

LOCATA_STATIC = "0d22b4c694dea5cf079673a2ec0856043025bafffa932b70b3f97d346d8d3715"


def evaluate(release, directory):
    source = replay.evaluation.rs.DirSource(directory)
    recordings = {}
    hashes = {}
    roster = sorted(
        p.parent.parent.relative_to(directory).as_posix()
        for p in directory.glob("*/task[12]/recording*/benchmark2/audio_array_benchmark2.wav")
    )
    if len(roster) != 31:
        raise ValueError(
            f"Expected 31 public NAO Task 1/2 recordings in {directory}, found {len(roster)}"
        )
    with tempfile.TemporaryDirectory() as tmp:
        model, hp = load_release(release, Path(tmp))
        for rec in roster:
            wave, truth, activity, coords, info = replay.evaluation.rs.load_recording(source, rec)
            hashes[rec] = info["files_sha256"]
            windows = wave[: len(truth) * 4000].reshape(-1, 4000, 8)
            outputs = predict_directions(model, hp, windows, coords)
            labels = outputs.argmax(axis=1).astype("uint8")
            scored = replay.counts(outputs, truth, activity)
            emitted = labels != 37
            silent = (activity == 0).all(axis=1)
            recordings[rec] = dict(
                **scored,
                total_model_detections=int(emitted.sum()),
                detections_without_any_reference_speech=int((emitted & silent).sum()),
                prediction_classes_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
                files_sha256=hashes[rec],
            )
    if digest_roster(hashes) != LOCATA_STATIC:
        raise ValueError(
            "LOCATA audio, microphone geometry, reference times, source tracks or VAD differ"
        )
    splits = {
        s: replay.summarize([r for name, r in recordings.items() if name.startswith(s + "/")])
        for s in ("dev", "eval")
    }
    return dict(
        source_revision=RELEASE,
        checkpoint_roster_sha256=CHECKPOINT,
        corpus_sha256=LOCATA_STATIC,
        files=sum(len(entries) for entries in hashes.values()),
        scope="Unamplified first eight microphones, 250 ms from sample zero, source VAD >=2/3 with valid reference angle, nearest active source, inclusive 10 degrees.",
        summary=replay.summarize(list(recordings.values())),
        per_split=splits,
        equal_split_recording_macro={
            k: float(np.mean([split[k] for split in splits.values()]))
            for k in ("macro_mae", "macro_acc10")
        },
        recordings=recordings,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path, help="pinned public PhaseCoder checkout")
    parser.add_argument(
        "--data-dir", required=True, type=Path, help="parent containing LOCATA dev/ and eval/"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(args.release, args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    Path(out.name).replace(args.output)
