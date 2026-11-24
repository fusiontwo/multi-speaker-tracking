"""Verify two complete NOTSOFAR runs from the same originals in separate PyTorch installations."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from common.file_hash import sha256_file
from scripts.compare_beyond_pretraining import load


def segments(row):
    return Counter((item["speaker"], item["start"], item["end"]) for item in row["segments"])


def compare(first, second):
    directories = (first, second)
    receipts = [json.loads((directory / "protocol.json").read_text()) for directory in directories]
    if receipts[0] != receipts[1] or len(receipts[0]["recordings"]) != 129:
        raise ValueError("Different source code, model weights, audio bytes, seed, order or roster")
    scores, runs = zip(*(load(directory) for directory in directories), strict=True)
    roster = set(receipts[0]["recordings"])
    nist = []
    for directory, score, rows in zip(directories, scores, runs, strict=True):
        verified = json.loads((directory / "nist_native.json").read_text())
        if (set(rows) != roster or set(verified["sessions"]) != roster
                or score["checkpoint_sha256"] != receipts[0]["checkpoint_sha256"]
                or verified["source_sha256"] != score["predictions_sha256"]
                or verified["log_sha256"] != sha256_file(directory / "nist_native.log.gz")
                or not verified["all_match_printed_precision"]):
            raise ValueError("Incomplete verification of scores, inputs or weights")
        nist.append(verified)
    if nist[0]["scorer_sha256"] != nist[1]["scorer_sha256"]:
        raise ValueError("Different native scorers")
    meetings = {}
    for sid in sorted(roster):
        a, b = (rows[sid] for rows in runs)
        for key in ("recording", "seed", "recording_seed", "seed_policy", "checkpoint_sha256",
                    "model_config", "feature_config", "decision_thresholds", "attention_backend"):
            if a[key] != b[key]:
                raise ValueError(f"Inference setting differs for {sid} ({key})")
        probabilities = [r["existence_probabilities"] for r in (a, b)]
        for row, vector in zip((a, b), probabilities, strict=True):
            if (row["decision_thresholds"] != {"activity": 0.5, "existence": 0.5}
                    or len(vector) != 9 or not all(math.isfinite(x) and 0 <= x <= 1 for x in vector)
                    or row["estimated_count"] != next((i for i, x in enumerate(vector) if x <= 0.5), len(vector))):
                raise ValueError(f"Invalid first-stop result for {sid}")
        left, right = segments(a), segments(b)
        terms = ("miss_seconds", "false_alarm_seconds", "confusion_seconds", "reference_speaker_seconds")
        meetings[sid] = dict(
            estimated_counts=[a["estimated_count"], b["estimated_count"]],
            slot_probability_max_abs=max(abs(x-y) for x,y in zip(*probabilities, strict=True)),
            intervals=[left.total(), right.total()],
            intervals_only_in_first=(left-right).total(), intervals_only_in_second=(right-left).total(),
            nist_max_abs_seconds=max(abs(nist[0]["sessions"][sid][k]-nist[1]["sessions"][sid][k]) for k in terms),
        )
    return dict(recordings=len(meetings), inputs_protocol_sha256=sha256_file(first/"protocol.json"),
                checkpoint_sha256=receipts[0]["checkpoint_sha256"],
                predictions_sha256=[s["predictions_sha256"] for s in scores],
                DER_percent=[100*s["DER"] for s in scores],
                counts_changed=sum(len(set(r["estimated_counts"]))>1 for r in meetings.values()),
                meetings_with_interval_changes=[sid for sid,r in meetings.items()
                    if r["intervals_only_in_first"] or r["intervals_only_in_second"]],
                maximum_slot_probability_difference=max(r["slot_probability_max_abs"] for r in meetings.values()),
                maximum_nist_component_difference_seconds=max(r["nist_max_abs_seconds"] for r in meetings.values()),
                meetings=meetings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = compare(args.first, args.second)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k != "meetings"}))
