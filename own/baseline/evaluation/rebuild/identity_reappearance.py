"""Score first onsets and reappearing IDs under a single meeting-wide assignment."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from evaluation.io import digest
from evaluation.rebuild.benchmark import registered_ids
from evaluation.rebuild.score import score_activity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("rttm", "uem", "predictions", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    reference = defaultdict(list)
    regions = defaultdict(list)
    for line in args.rttm.read_text().splitlines():
        _, sid, _, start, length, _, _, speaker, *_ = line.split()
        reference[sid].append(
            dict(speaker=speaker, start=float(start), end=float(start) + float(length))
        )
    for line in args.uem.read_text().splitlines():
        sid, _, start, end = line.split()
        regions[sid].append([float(start), float(end)])
    sessions = registered_ids("ami")
    if (
        set(reference) != sessions
        or set(regions) != sessions
        or {p.stem for p in args.predictions.glob("*.json")} != sessions
    ):
        raise ValueError("Expected exactly the registered AMI split")
    rows = {}
    for sid in sorted(sessions):
        pred = json.loads((args.predictions / (sid + ".json")).read_text())
        pred.setdefault("peak_cuda_allocated_bytes", None)
        ref = dict(
            uem=regions[sid], duration=pred["input_seconds"], reference=reference[sid]
        )
        metrics = score_activity(ref, pred)
        rows[sid] = {
            k: int(metrics[k])
            for k in (
                "insertion_events",
                "insertion_misses",
                "reappearance_events",
                "reappearance_misses",
            )
        }
    report = dict(
        reference=digest(args.rttm),
        uem=digest(args.uem),
        rows=rows,
        totals={k: sum(r[k] for r in rows.values()) for k in next(iter(rows.values()))},
        definition="30s gap, first min(2s, turn duration), miss if <50% covered by globally mapped ID",
    )
    args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
