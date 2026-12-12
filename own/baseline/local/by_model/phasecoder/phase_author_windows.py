"""Join author-selected 250 ms windows to existing native decisions using exact recording/time keys."""

import argparse
import csv
import gzip
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[3]
PRIOR = BASE / "audit/completion-20261212"


def native(dataset):
    if dataset.startswith("rsl-"):
        with gzip.open(PRIOR / f"{dataset}-frames.csv.gz", "rt") as f:
            for r in csv.DictReader(f):
                cls = int(r["class"])
                yield (
                    (r["recording"], int(r["frame_start_ms"])),
                    (None if cls == 37 else cls * 10 - 180),
                )
    elif dataset == "task3":
        rows = json.loads((BASE / "audit/closure-20261212/task3.json").read_text())[
            "windows"
        ]
        for r in rows:
            yield (
                (r["recording"], r["window"] * 250),
                r["forced_deg"] if r["emitted"] else None,
            )
    else:
        with (PRIOR / "locata-frames.csv").open() as f:
            for r in csv.DictReader(f):
                yield (
                    (r["recording_id"], round(float(r["timestamp"]) * 1000) - 125),
                    (None if int(r["no_source"]) else float(r["predicted_azimuth"])),
                )


def join(dataset, manifest, out):
    # Manifest lists the authorized scorer roster, including its own reference/mask/aggregation columns.
    # Only append decisions. Different calendars, dimensions or missing assets require explicit reconciliation.
    with manifest.open() as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        if (
            not columns
            or not {"recording", "frame_start_ms"} <= set(columns)
            or {"native_no_source", "native_azimuth_deg"} & set(columns)
        ):
            raise ValueError(
                "Expected recording, frame_start_ms and optionally author-supplied score fields"
            )
        rows = list(reader)
    keys = [(r["recording"], int(r["frame_start_ms"])) for r in rows]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Missing or duplicate manifest windows")
    lookup = {}
    needed = set(keys)
    for key, angle in native(dataset):
        if key in needed:
            if key in lookup:
                raise ValueError(f"Duplicate archived frame {key}")
            lookup[key] = angle
    missing = needed - lookup.keys()
    if missing:
        raise ValueError(
            f"{len(missing)} author windows lack aligned predictions. First: {min(missing)}"
        )
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=columns + ["native_no_source", "native_azimuth_deg"]
        )
        writer.writeheader()
        for key, row in zip(keys, rows, strict=True):
            angle = lookup[key]
            writer.writerow(
                dict(row, native_no_source=int(angle is None), native_azimuth_deg=angle)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("rsl-dev", "rsl-test", "task12", "task3"))
    p.add_argument("manifest", type=Path)
    p.add_argument("new_output", type=Path)
    a = p.parse_args()
    join(a.dataset, a.manifest, a.new_output)
