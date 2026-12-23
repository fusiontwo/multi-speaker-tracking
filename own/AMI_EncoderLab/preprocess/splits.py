"""Immutable AMI Full-corpus-ASR assignment, before any audio windowing."""

import csv
import hashlib
from pathlib import Path
from tools.paths import DATA_DIR

# AMI-diarization-setup 67c2d53 lists, joined with UEM and meetings.xml.
CHECKSUMS = {
    "train": "80a41125b716e767c36987ea82cad71552516550aa03880c32f064d06e66d18a",
    "dev": "e27b9cbde8e4580374142e23bed53fe64d563ce8ffb30c8671c8cd3dcb1f1002",
    "test": "84d5042a83d3133a3f35d9e75f2397d8ba15ed277cc8f78db199cab035ed5959",
}


def partitions(root=DATA_DIR):
    meetings, speakers, result = set(), set(), {}
    for split, sha in CHECKSUMS.items():
        file = Path(root) / "splits" / f"{split}.tsv"
        with file.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        ids = {row["meeting"] for row in rows}
        people = {s for row in rows for s in row["speakers"].split(",")}
        if len(ids) != len(rows) or ids & meetings or people & speakers:
            raise ValueError(
                f"Split leakage or duplicate in {split}: {ids & meetings}, {people & speakers}"
            )
        if hashlib.sha256(file.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Changed AMI split: {file}")
        meetings.update(ids)
        speakers.update(people)
        result[split] = {r["meeting"]: float(r["seconds"]) for r in rows}
    return result


def split_of(meeting):
    for part, meetings in partitions().items():
        if meeting in meetings:
            return part
    raise ValueError(f"Unknown AMI meeting: {meeting}")


if __name__ == "__main__":
    for part, group in partitions().items():
        print(
            f"{part:5}  {len(group):3d} meetings  {sum(group.values()) / 3600:6.2f} h"
        )
