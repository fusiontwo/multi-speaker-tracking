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


def unknown_exclusion(rows, corpus):
    """Bound the effect of the missing recording ID without selecting any test recording."""
    candidates = [name for name in rows if "/task2/" in name]
    if len(candidates) != 15:
        raise ValueError("Expected all 15 released task-2 recordings")
    source_counts = {}
    results = []
    for omitted in candidates:
        labels = sorted((corpus / omitted).parent.glob("position_source_*.txt"))
        if not labels:
            raise ValueError(f"Missing source-position annotations for {omitted}")
        source_counts[omitted] = {p.name:digest(p) for p in labels}
        scores = []
        for split in ("dev", "eval"):
            errors = [err for name, row in rows.items() if name.startswith(split+"/") and name != omitted
                      for err in row["active_frame_errors"]]
            scores.append(summarize(errors))
        results.append([float(np.mean([s[metric] for s in scores])) for metric in
                        ("accuracy_pct", "conditional_mae_degrees")])
    return dict(possible_rosters=len(candidates), task2_source_position_sha256=source_counts,
                accuracy_range_pct=[min(r[0] for r in results), max(r[0] for r in results)],
                conditional_mae_range_degrees=[min(r[1] for r in results), max(r[1] for r in results)],
                published_accuracy_pct=86.96, published_mae_degrees=7.44,
                target_accuracy_in_range=min(r[0] for r in results) <= 86.96 <= max(r[0] for r in results),
                scope="One unknown task-2 exclusion at fixed preprocessing, decoder, VAD and averaging. All possible omissions used only to bound sensitivity. No roster selected.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--roster-diagnostic-output", type=Path)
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
    if args.roster_diagnostic_output:
        sensitivity = unknown_exclusion(rows, args.corpus)
        sensitivity["prediction_sha256"] = digest(args.output)
        with args.roster_diagnostic_output.open("x") as stream:
            json.dump(sensitivity, stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
