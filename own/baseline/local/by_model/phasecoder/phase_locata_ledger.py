"""Export the local dominant-source scorer, including every unscored 250 ms window."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "audit"
OLD = ROOT / "protocol-recovery-20261211"
AUTHOR_RUN = ROOT / "ivan-20261212"


def export(output):
    info = json.loads((OLD / "locata-failure.json").read_bytes())["files"]
    dominant = json.loads((AUTHOR_RUN / "phase-locata-dominant.json").read_bytes())
    rows = []
    with np.load(OLD / "locata-heads.npz") as z:
        for name, ref in sorted(dominant["recordings"].items()):
            split, task, _ = name.split("/")
            prefix = name.replace("/", "-") + "__"
            classes = z[prefix + "azimuth_logits"].argmax(1)
            fractions = z[prefix + "source_vad_fraction"]
            truth = z[prefix + "truth_degrees"]
            times = z[prefix + "time_center_s"]
            refs = dict(
                zip(ref["valid_frames"], ref["dominant_source_indices"], strict=True)
            )
            sources = info[name]["sources"]
            for i, cls in enumerate(classes):
                active = np.flatnonzero(fractions[i] >= 2 / 3)
                valid = len(active) > 0 and np.isfinite(truth[i, active]).all()
                if valid != (i in refs):
                    raise ValueError(
                        f"Reference frame mismatch in {name} at {times[i]}"
                    )
                emitted = cls != 37
                pred = int(cls) * 10 - 180 if emitted else None
                error = None
                if valid and emitted:
                    error = abs((pred - truth[i, refs[i]] + 180) % 360 - 180)
                mask = (
                    "active"
                    if valid
                    else (
                        "silent" if not fractions[i].any() else "transition_or_invalid"
                    )
                )
                rows.append(
                    dict(
                        recording_id=name,
                        task_id=task,
                        split=split,
                        timestamp=times[i],
                        active_source_ids=json.dumps([sources[j] for j in active]),
                        reference_azimuths=json.dumps(
                            [
                                float(truth[i, j]) if np.isfinite(truth[i, j]) else None
                                for j in active
                            ]
                        ),
                        dominant_source_id=sources[refs[i]] if valid else None,
                        predicted_azimuth=pred,
                        no_source=int(not emitted),
                        valid_mask=int(valid),
                        population=mask,
                        angular_error=error,
                        hit=int(error <= 10) if error is not None else None,
                    )
                )
    by_record = Counter(
        r["recording_id"] for r in rows if r["angular_error"] is not None
    )
    by_split = Counter(name.split("/")[0] for name in by_record)
    for row in rows:
        row["aggregation_weight"] = (
            1
            / (len(by_split) * by_split[row["split"]] * by_record[row["recording_id"]])
            if row["angular_error"] is not None
            else 0.0
        )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "locata-frames.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    # Recompute from the serialized, flat ledger with a weighted dot product.
    with path.open() as f:
        ledger = list(csv.DictReader(f))
    scored = [r for r in ledger if r["angular_error"]]
    w = np.array([float(r["aggregation_weight"]) for r in scored])
    e = np.array([float(r["angular_error"]) for r in scored])
    result = [w @ e, 100 * (w @ (e <= 10))]
    np.testing.assert_allclose(w.sum(), 1)
    np.testing.assert_allclose(result, dominant["summary"]["native_emitted"]["macro"])
    summary = dict(
        frames=len(ledger),
        population=dict(Counter(r["population"] for r in ledger)),
        emitted_by_population=dict(
            Counter(r["population"] for r in ledger if r["no_source"] == "0")
        ),
        scored_recordings_by_split=dict(by_split),
        macro=result,
        scored=len(scored),
        hits=int((e <= 10).sum()),
    )
    (output / "locata-aggregation.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    export(p.parse_args().output)
