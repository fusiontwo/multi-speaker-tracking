"""Build single-utterance classifier requests from the language-only projections."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
VIEWS = ROOT / "manifests/L"
KEY = ["meeting_id", "utterance_id", "start_time", "end_time", "duration"]
SCHEMA = KEY + ["predicted_speaker", "inference_status", "inference_time"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_rows(name, columns):
    with (VIEWS / name).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames) != set(KEY + columns):
            raise ValueError(f"Unexpected columns in {name}")
        return list(reader)


def inputs():
    instruction = json.loads((BASE.parent / "configs/model.json").read_text())["system"]
    profiles = defaultdict(lambda: defaultdict(list))
    for r in read_rows("enrollment.csv", ["speaker", "text"]):
        profiles[r["meeting_id"]][r["speaker"]].append(r["text"])
    if any(len(examples) != 3 for profile in profiles.values() for examples in profile.values()):
        raise ValueError("Each enrolled speaker must have three examples")
    records = []
    for row in read_rows("evaluation.csv", ["history", "text"]):
        roster = dict(sorted(profiles[row["meeting_id"]].items()))
        content = json.dumps(dict(enrollment=roster, previous_utterances=json.loads(row["history"]),
                                  current_utterance=row["text"]), ensure_ascii=False)
        original = f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"
        records.append(({k: row[k] for k in KEY}, content, tuple(roster), sha(original.encode())))
    return instruction, records
