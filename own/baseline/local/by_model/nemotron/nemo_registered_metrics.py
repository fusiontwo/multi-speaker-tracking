"""Score saved public RTTMs against each registered model-card metric and frozen tolerance."""

import argparse
import csv
import json
from pathlib import Path

from nemo_inputs import BASE, CONDITIONS


def conditions():
    with (BASE / "PRACTICAL_REPRODUCTION_LEDGER.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["model"] == "nemotron"]


def compare(cell, observed, evidence):
    results = []
    ds = cell["dataset"]
    latency = cell["condition"].split()[0]
    metrics = json.loads(cell["metrics"])
    for key, spec in metrics.items():
        score = observed[key] if observed else None
        delta = score - float(spec["paper"]) if observed else None
        results.append(
            dict(
                condition_id=cell["condition_id"],
                dataset=ds,
                latency_s=latency,
                metric=key,
                target=spec["paper"],
                measured=score,
                difference=delta,
                tolerance=spec["practical_tolerance"],
                numerical_pass=abs(delta) <= float(spec["practical_tolerance"]) + 1e-10
                if observed
                else None,
                pinned_run=evidence,
            )
        )
    return results


def run(archive, output):
    from nemo_licensed import rescore

    registry = conditions()
    results = []
    for cell in registry:
        ds = cell["dataset"]
        latency = cell["condition"].split()[0]
        evidence = None
        observed = {}
        if ds in CONDITIONS:
            folder = archive / (CONDITIONS[ds] + "-" + latency)
            evidence = str(folder.relative_to(BASE))
            rows = [
                json.loads(line)
                for line in (folder / "audio.jsonl").read_text().splitlines()
            ]
            sessions = {Path(r["audio_filepath"]).stem: r for r in rows}
            receipt = json.loads((folder / "score.json").read_bytes())
            if len(sessions) != len(rows) or len(rows) != receipt["recordings"]:
                raise ValueError("Incomplete session roster")
            groups = [(3, 4), (5, 7)] if ds.startswith("NOTSOFAR") else []
            observed = rescore(sessions, folder / "rttm", 0.0, groups)
            if abs(observed["DER_percent"] - receipt["DER"]) > 0.001:
                raise ValueError(f"Independent DER mismatch in {folder}")
        results.extend(compare(cell, observed, evidence))
    with output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.archive.resolve(), a.output)
