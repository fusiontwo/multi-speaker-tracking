"""Replay every published LOCATA NAO static recording under the frozen transfer decoder."""
import argparse
import json
from pathlib import Path

import numpy as np

from baselines.phasecoder.extractor import PhaseCoderExtractor
from evaluation.io import digest
from evaluation.locata import load_recording
from evaluation.phasecoder_transfer import common_gain, score


def summarize(errors):
    finite = [e for e in errors if e is not None]
    return {"active_frames": len(errors), "abstentions": len(errors) - len(finite),
            "hits": sum(e <= 10 for e in finite), "accuracy_pct": 100 * sum(e <= 10 for e in finite) / len(errors),
            "conditional_mae_degrees": float(np.mean(finite)) if finite else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = PhaseCoderExtractor()
    rows = {}
    splits = {}
    tasks = {"task1": 0, "task2": 0}
    for split in ["dev", "eval"]:
        listing = json.loads((args.corpus / (split + "_archive_listing.json")).read_text())
        names = sorted(x["name"] for x in listing if
                       x["name"].endswith("/benchmark2/audio_array_benchmark2.wav") and
                       Path(x["name"]).parts[1] in tasks)
        split_errors = []
        for name in names:
            path = args.corpus / name
            tasks[path.relative_to(args.corpus).parts[1]] += 1
            windows, xyz, frames, _ = load_recording(path.parent, list(range(8)))
            gain, _ = common_gain(windows, 0.9)
            result = model.extract((windows * gain).reshape(-1, 8), 16000, xyz, batch_size=8)
            bins = np.argmax(result["azimuth"], axis=1)
            scored = [score(dict(f, azimuth_bin=int(k))) for f, k in zip(frames, bins, strict=True)]
            errors = [r["nearest_error_degrees"] for r in scored if r["active_source_count"]]
            rows[name] = {"wave_sha256": digest(path), "bins": bins.tolist(), "gain": gain,
                          "active_frame_errors": errors, **summarize(errors)}
            split_errors.extend(errors)
            print(name, len(errors), flush=True)
        splits[split] = summarize(split_errors)
    if tasks != {"task1": 16, "task2": 15}:
        raise ValueError(f"Unexpected published archive roster {tasks}")
    report = {"decoder_protocol_sha256": digest("docs/reproduction/phasecoder_holdout.json"),
              "split_metrics": splits, "recordings_by_task": tasks,
              "unweighted_split_mean": {k: float(np.mean([v[k] for v in splits.values()]))
                                        for k in ("accuracy_pct", "conditional_mae_degrees")},
              "paper_recording_counts": [16, 14], "paper_excluded_task2_recording": None,
              "scope": "All released static NAO recordings. The signed decoder and gain were previously investigated on these data. No recording excluded by its score.",
              "recordings": rows}
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
