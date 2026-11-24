"""Check the paper's ordered-existence assumption on the original, unsorted model outputs."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from common.file_hash import sha256_file


def verify(directory):
    report = json.loads((directory / "score.json").read_text())
    pred = directory / "predictions.jsonl"
    if sha256_file(pred) != report["predictions_sha256"]:
        raise ValueError("Prediction bytes changed")
    meetings = {}
    with pred.open() as stream:
        for line in stream:
            r = json.loads(line)
            key = r["session"]
            p = r["existence_probabilities"]
            if (key in meetings or r["checkpoint_sha256"] != report["checkpoint_sha256"]
                    or not all(math.isfinite(x) and 0 <= x <= 1 for x in p)
                    or len(p) != r["model_config"]["max_speakers"] + 1):
                raise ValueError(f"Invalid existence sequence for {key}")
            threshold = r["decision_thresholds"]["existence"]
            stop = next((i for i,v in enumerate(p) if v <= threshold), len(p))
            expected = report["sessions"][key]["estimated"]
            if threshold != .5 or stop != r["estimated_count"] or stop != expected:
                raise ValueError(f"Decision rule mismatch for {key}")
            meetings[key] = dict(first_stop=stop, reference=report["sessions"][key]["reference"],
                                 adjacent_ascents=sum(b > a for a,b in zip(p,p[1:])),
                                 above_threshold_after_stop=sum(x > threshold for x in p[stop+1:]))
    if meetings.keys() != report["sessions"].keys():
        raise ValueError("Incomplete original predictions")
    return dict(checkpoint_sha256=report["checkpoint_sha256"], predictions_sha256=report["predictions_sha256"],
                recordings=len(meetings), nonmonotonic=sum(r["adjacent_ascents"] > 0 for r in meetings.values()),
                recordings_with_later_active_slots=sum(r["above_threshold_after_stop"] > 0 for r in meetings.values()),
                first_stop_histogram=Counter(r["first_stop"] for r in meetings.values()), meetings=meetings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    result = {str(p):verify(p) for p in args.runs}
    with args.output.open("x") as stream:
        json.dump(dict(runs=result, scope="Forward outputs and first-stop counts are unchanged. Section III-A assumes non-increasing existence. Later positive slots diagnose violations; they are not new speaker assignments."), stream, indent=2)
