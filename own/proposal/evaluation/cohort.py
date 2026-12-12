"""Frozen eligibility rules shared by acquisition and manifest construction."""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = {"eval_set": "240825.1_eval_full_with_GT", "dev_set": "240825.1_dev1",
            "train_set": "240825.1_train"}
DEVICE = "mc_plaza_0"

def partition(path):
    rows = json.loads(path.read_text())
    rows = [dict(r, utterance_id=f"u{i:04}") for i, r in enumerate(rows)
            if r["text"].strip() not in ("", "<BA/>") and r["end_time"] > r["start_time"]]
    rows.sort(key=lambda r: (r["start_time"], r["end_time"], r["utterance_id"]))
    roster = {r["speaker_id"] for r in rows}
    clean = [r for r in rows if not any(
        q is not r and q["start_time"] < r["end_time"] and q["end_time"] > r["start_time"]
        for q in rows)]
    first = defaultdict(list)
    for r in clean:
        if len(first[r["speaker_id"]]) < 3:
            first[r["speaker_id"]].append(r)
    if len(roster) < 2 or any(len(first[s]) != 3 for s in roster):
        return rows, [], []
    enroll = sorted((r for group in first.values() for r in group), key=lambda r:r["start_time"])
    cutoff = max(r["end_time"] for r in enroll)
    return rows, enroll, [r for r in clean if r["start_time"] >= cutoff]
