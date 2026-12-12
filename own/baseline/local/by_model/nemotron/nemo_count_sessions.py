"""Independently count saved RTTM identities and attribute unmatched tracks by speech overlap."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linear_sum_assignment


def tracks(path, region):
    full = set()
    clipped = defaultdict(list)
    for line in path.read_text().splitlines():
        f = line.split()
        if not f or f[0] != "SPEAKER":
            continue
        start = float(f[3])
        end = start + float(f[4])
        if end <= start:
            continue
        full.add(f[7])
        start, end = max(start, region[0]), min(end, region[1])
        if end > start:
            clipped[f[7]].append((start, end))
    for spk, segs in clipped.items():
        merged = []
        for a, b in sorted(segs):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
            else:
                merged.append((a, b))
        clipped[spk] = merged
    return dict(sorted(clipped.items())), sorted(full - clipped.keys())


def overlap(a, b):
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        x, y = a[i]
        u, v = b[j]
        total += max(0.0, min(y, v) - max(x, u))
        if y <= v:
            i += 1
        else:
            j += 1
    return total


def session(row, folder):
    uid = Path(row["audio_filepath"]).stem
    region = [row["offset"], row["offset"] + row["duration"]]
    ref, excluded_ref = tracks(Path(row["rttm_filepath"]), region)
    hyp, excluded_hyp = tracks(folder / "rttm" / (uid + ".rttm"), region)
    shared = np.array(
        [[overlap(a, b) for b in hyp.values()] for a in ref.values()]
    ).reshape(len(ref), len(hyp))
    i, j = linear_sum_assignment(shared, maximize=True)
    mapping = {list(ref)[a]: list(hyp)[b] for a, b in zip(i, j) if shared[a, b] > 0}
    durations = lambda d: {k: round(sum(b - a for a, b in s), 4) for k, s in d.items()}
    return dict(
        id=uid,
        reference=durations(ref),
        prediction=durations(hyp),
        hypothesis_for_reference=mapping,
        overlap_seconds=shared.round(3).tolist(),
        excluded_reference=excluded_ref,
        excluded_prediction=excluded_hyp,
        explicit_uem=row.get("uem_filepath"),
        delta=len(hyp) - len(ref),
    )


def run(base, out):
    with (base / "audit/completion-20261212/nemotron-card.csv").open() as stream:
        cells = list(csv.DictReader(stream))
    summary = {}
    sessions = {}
    for cid in sorted(
        {r["condition_id"] for r in cells if r["numerical_pass"] == "False"}
    ):
        group = [r for r in cells if r["condition_id"] == cid]
        folder = base / group[0]["pinned_run"]
        rows = [
            session(json.loads(line), folder)
            for line in (folder / "audio.jsonl").read_text().splitlines()
        ]
        assert len(rows) == len({r["id"] for r in rows}) and all(
            r["explicit_uem"] is None for r in rows
        )
        logged = re.findall(
            r"Wrong Spk. Count with uniq_id: (\S+?), Ref: (\d+), Hyp: (\d+)",
            (folder / "inference.log").read_text(),
        )
        errors = [
            (r["id"], str(len(r["reference"])), str(len(r["prediction"])))
            for r in rows
            if r["delta"]
        ]
        if sorted(logged) != sorted(errors):
            raise ValueError(f"Saved NeMo inference log differs for {cid}")
        sessions[cid] = rows
        n = len(rows)
        error = sum(abs(r["delta"]) for r in rows)
        correct = sum(r["delta"] == 0 for r in rows)
        observed = {"SCA_percent": 100 * correct / n, "speaker_count_MAE": error / n}
        metrics = {}
        for r in group:
            k = r["metric"]
            if k not in observed:
                continue
            assert abs(observed[k] - float(r["measured"])) < 1e-9
            unit = 100 / n if k == "SCA_percent" else 1 / n
            num = round(float(r["target"]) / unit)
            metrics[k] = dict(
                measured=observed[k],
                published=r["target"],
                resolution=unit,
                nearest_published_numerator=num,
                local_numerator=correct if k == "SCA_percent" else error,
                difference_in_count_units=(correct if k == "SCA_percent" else error)
                - num,
            )
        summary[cid] = dict(
            n=n,
            over=sum(r["delta"] > 0 for r in rows),
            under=sum(r["delta"] < 0 for r in rows),
            correct=correct,
            pinned_log_errors_verified=len(logged),
            absolute_error=error,
            metrics=metrics,
        )
    out.write_text(
        json.dumps(dict(summary=summary, sessions=sessions), indent=1, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(Path(__file__).resolve().parents[3], p.parse_args().output)
