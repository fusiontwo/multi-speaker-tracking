"""Update registered cells from complete new runs, retaining the frozen measurements elsewhere."""
import argparse
import csv
import json
from pathlib import Path

from nemo_inputs import BASE, CONDITIONS, expected_inputs, hash_file
from nemo_registered_metrics import compare, conditions

REV = "ca3f93a516ff172e32951928aea6f96a977a7600"
LICENSED = {
    "dihard3": ("DIHARD III", "dihard3_eval.json", 0.0, [(1, 4), (5, 9)]),
    "callhome2": ("CALLHOME-Part2", "callhome_part2_eval.json", 0.25, [(n, n) for n in range(2, 7)]),
}


def roster(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_id = {Path(row["audio_filepath"]).stem: row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError(f"Duplicate recording in {path}")
    return by_id


def scores(folder):
    from nemo_licensed import rescore
    receipt = json.loads((folder / "score.json").read_text())
    rows = roster(folder / "audio.jsonl")
    if len(rows) != receipt["recordings"]:
        raise ValueError(f"Incomplete run in {folder}")
    if receipt.get("dataset") in LICENSED:
        ds, source, collar, groups = LICENSED[receipt["dataset"]]
        expected = roster(BASE / "audit/ivan-20261212/manifests" / source)
        if (rows.keys() != expected.keys() or receipt["source_revision"] != REV
                or hash_file(folder / "audio.jsonl") != receipt["manifest_sha256"]
                or hash_file(folder / "inputs.sha256.json") != receipt["input_hashes_sha256"]):
            raise ValueError(f"Licensed roster or provenance differs in {folder}")
        hashes = json.loads((folder / "inputs.sha256.json").read_text())
        for uid, row in rows.items():
            for k in ("offset", "duration"):
                if row[k] != expected[uid][k]:
                    raise ValueError(f"Timeline differs for {uid}")
            for k, sha in hashes[uid].items():
                if hash_file(Path(row[k])) != sha:
                    raise ValueError(f"Input digest differs for {uid} {k}")
        expected_der = receipt["DER_percent"]
    else:
        code = receipt["condition"]
        ds, = [label for label, slug in CONDITIONS.items() if slug == code]
        if rows.keys() != expected_inputs(code).keys() or receipt["revision"] != REV:
            raise ValueError(f"Public roster or revision differs in {folder}")
        groups = [(3, 4), (5, 7)] if ds.startswith("NOTSOFAR") else []
        collar, expected_der = 0.0, receipt["DER"]
    observed = rescore(rows, folder / "rttm", collar, groups)
    if abs(observed["DER_percent"] - expected_der) > 0.001:
        raise ValueError(f"Independent DER differs in {folder}")
    cell, = [r for r in conditions() if r["dataset"] == ds and r["condition"] == receipt["latency"] + " s"]
    return compare(cell, observed, str(folder.resolve()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("runs", nargs="*", type=Path, help="Complete per-latency output directories")
    a = p.parse_args()
    with (BASE / "audit/completion-20261212/nemotron-card.csv").open() as f:
        prior = list(csv.DictReader(f))
    key = lambda r: (r["condition_id"], r["metric"])
    updates = {}
    for folder in a.runs:
        for r in scores(folder):
            if key(r) in updates:
                raise ValueError(f"Two runs for {key(r)}")
            updates[key(r)] = r
    keys = {key(row) for row in prior}
    if len(keys) != len(prior) or len(keys) != 140 or not updates.keys() <= keys:
        raise ValueError("Registered metric roster differs")
    with a.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=prior[0])
        writer.writeheader()
        writer.writerows(updates.get(key(row), row) for row in prior)


if __name__ == "__main__":
    main()
