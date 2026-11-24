"""Reconstruct which targets survive the PATSE training filter across the complete frozen plan."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from common.file_hash import sha256_file


def window_counts(scene):
    # gpuRIR passes Tmax and Fs as float in python_bind.cpp and rounds up to an even size.
    tmax = (40 / 60) * scene["RT60"]
    length = math.ceil(float(np.float32(tmax) * np.float32(16000)))
    length += length % 2
    counts = Counter()
    for speaker in scene["speakers"]:
        intervals = []
        for event in speaker["events"]:
            start = event["start_sample"]
            stop = min(960000, start + event["used_samples"] + length - 1)
            if intervals and start <= intervals[-1][1]:
                intervals[-1][1] = max(intervals[-1][1], stop)
            else:
                intervals.append([start, stop])
        for start in range(0, 960000 - 64000 + 1, 32000):
            active = sum(max(0, min(start + 64000, end) - max(start, begin)) for begin, end in intervals)
            state = "silent" if active == 0 else "active" if active == 64000 else "mixed"
            counts[state] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan_dir", "history", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    receipt = json.loads((args.plan_dir / "plan.json").read_text())
    plan = args.plan_dir / "scenes.jsonl"
    if sha256_file(plan) != receipt["plan_sha256"]:
        raise ValueError("Scene specifications changed")
    history_bytes = args.history.read_bytes()
    history = json.loads(history_bytes)
    actual = {r["session"]:r["windows"] for r in history if r["epoch"] == 1}
    rows = {}
    splits = {}
    rosters = Counter()
    for line in plan.read_text().splitlines():
        scene = json.loads(line)
        sid, split = scene["session"], scene["split"]
        if sid in rows:
            raise ValueError(f"Duplicate scene {sid}")
        counts = window_counts(scene)
        if sid in actual and counts["mixed"] != actual[sid]:
            raise ValueError(f"Mixed-window count disagrees with rendered audio for {sid}")
        rows[sid] = dict(counts)
        splits.setdefault(split, Counter()).update(counts)
        rosters[split] += 1
    if rosters != {"train":3000,"dev":360} or not actual or actual.keys() - rows.keys():
        raise ValueError("Invalid full scene plan or training history")
    proof = dict(plan_sha256=receipt["plan_sha256"], history_sha256=hashlib.sha256(history_bytes).hexdigest(),
                 render_verified_rooms=len(actual), rooms=rosters, windows=splits, per_room=rows,
                 scope="Counts under the frozen reconstructed renderer's interval mask and training window length. "
                       "Mixed windows are eligible for the historical optimizer. No evaluation data are read.")
    with args.output.open("x") as stream:
        json.dump(proof, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k:v for k,v in proof.items() if k != "per_room"}))


if __name__ == "__main__":
    main()
