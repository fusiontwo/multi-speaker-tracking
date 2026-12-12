"""Rescore both archived predictions for the actual DER cells of NVIDIA Table 1 at zero collar."""

import csv
import hashlib
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

BASE = Path(__file__).resolve().parents[3]
HERE = BASE / "audit/priority-20261210"
LATENCIES = ("30.4", "1.04", "0.32")
# arXiv:2611.12246v1 Table 1. Keep separate from the 0.64 s model-card condition.
TARGETS = {
    "DIHARD III": (12.73, 13.18, 13.55),
    "CALLHOME-Part2": (9.10, 10.29, 11.32),
    "AliMeeting Test Near": (6.40, 6.59, 7.19),
    "AliMeeting Test Far": (10.47, 10.80, 11.60),
    "AMI Test MHM": (9.25, 9.48, 10.05),
    "AMI Test SDM": (11.14, 12.80, 12.95),
    "NOTSOFAR1 MHM": (6.77, 7.70, 8.65),
    "NOTSOFAR1 SC": (11.00, 12.77, 14.53),
}
N = {
    "AliMeeting Test Near": 20,
    "AliMeeting Test Far": 20,
    "AMI Test MHM": 16,
    "AMI Test SDM": 16,
    "NOTSOFAR1 MHM": 160,
    "NOTSOFAR1 SC": 160,
}


@lru_cache(maxsize=2048)
def annotations(path):
    segments = []
    raw = path.read_bytes()
    for line in raw.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        assert fields[0] == b"SPEAKER" and len(fields) >= 8
        # NVIDIA's rttm_to_labels rounds the start and duration independently to milliseconds.
        start = round(float(fields[3]), 3)
        duration = round(float(fields[4]), 3)
        segments.append(
            (int(round(1000000 * start)), int(round(1000000 * (start + duration))), fields[7])
        )
    return segments, hashlib.sha256(raw).hexdigest()


def score(ref, hyp, start, stop):
    def clip(segs):
        return [
            (max(a, start), min(b, stop), name) for a, b, name in segs if min(b, stop) > max(a, start)
        ]

    ref, hyp = clip(ref), clip(hyp)
    bounds = np.unique([start, stop] + [v for a, b, _ in ref + hyp for v in (a, b)])
    widths = np.diff(bounds)

    def activity(segs):
        if not segs:
            return np.zeros((len(widths), 0), dtype=bool)
        a, b, labels = zip(*segs)
        _, idx = np.unique(labels, return_inverse=True)
        change = np.zeros((len(bounds), int(idx.max()) + 1), dtype=np.int32)
        np.add.at(change, (np.searchsorted(bounds, a), idx), 1)
        np.add.at(change, (np.searchsorted(bounds, b), idx), -1)
        return change.cumsum(axis=0)[:-1] > 0

    r, h = activity(ref), activity(hyp)
    overlap = r.T @ (widths[:, None] * h)
    i, j = linear_sum_assignment(overlap, maximize=True)
    reference = int(widths @ r.sum(axis=1))
    error = int(widths @ np.maximum(r.sum(axis=1), h.sum(axis=1)) - overlap[i, j].sum())
    return error, reference


def sources(metric, ds, lat):
    if metric["evidence"] == "research_baseline/paper_faithful/nemotron_20261202.csv":
        with (BASE / "local/research_baseline/paper_faithful/nemotron_20261202.csv").open() as f:
            (row,) = [
                r
                for r in csv.DictReader(f)
                if r["dataset"] == ds
                and r["metric"] == "DER_percent"
                and r["paper_condition"] == f"latency {lat} s"
            ]
        paths = row["source_record"].split(";")
    else:
        paths = [n for n in json.loads(metric["evidence"]) if n.startswith(".artifacts/outputs/")]
    if not paths and ds == "AMI Test SDM" and lat == "0.32":
        paths = [f".artifacts/outputs/nemo-official-{stack}-sdm-0.32" for stack in ("cu13", "cu12")]
    assert len(paths) == 2, (ds, lat, paths)
    return [(BASE / n).parent if n.endswith("/score.json") else BASE / n for n in paths]


def measure(folder, n):
    manifest = (folder / "audio.jsonl").read_bytes()
    rows = [json.loads(line) for line in manifest.splitlines()]
    ids = [Path(r["audio_filepath"]).stem for r in rows]
    assert len(set(ids)) == len(ids) == n, (folder, len(ids))
    assert set(ids) == {p.stem for p in (folder / "rttm").glob("*.rttm")}
    sums = {}
    receipts = {}
    for uid, row in zip(ids, rows):
        ref, rh = annotations(Path(row["rttm_filepath"]))
        hyp, hh = annotations(folder / "rttm" / f"{uid}.rttm")
        assert not row.get("uem_filepath"), row.get("uem_filepath")
        start, stop = [round(t * 1e6) for t in (row["offset"], row["offset"] + row["duration"])]
        sums[uid] = score(ref, hyp, start, stop)
        receipts[uid] = (rh, hh, start, stop)
    err, den = map(int, np.sum(list(sums.values()), axis=0))
    summary = dict(
        path=str(folder.relative_to(BASE) if folder.is_relative_to(BASE) else folder),
        DER=100 * err / den,
        error_seconds=err / 1e6,
        speaker_seconds=den / 1e6,
        recordings=n,
        manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        score_inputs_sha256=hashlib.sha256(json.dumps(receipts, sort_keys=True).encode()).hexdigest(),
    )
    return summary, sums, {uid: (rec[0], rec[2], rec[3]) for uid, rec in receipts.items()}


def stack_sensitivity(results):
    (_, a, reference_a), (_, b, reference_b) = results
    assert reference_a == reference_b and a.keys() == b.keys()
    assert all(a[k][1] == b[k][1] for k in a)
    denom = sum(ref for _, ref in a.values())
    low = sum(min(a[k][0], b[k][0]) for k in a)
    high = sum(max(a[k][0], b[k][0]) for k in a)
    driver = max(a, key=lambda k: abs(a[k][0] - b[k][0]))
    return dict(
        minimum_DER=100 * low / denom,
        maximum_DER=100 * high / denom,
        largest_difference_recording=driver,
        largest_difference_pp=100 * abs(a[driver][0] - b[driver][0]) / denom,
    )


def main():
    assert score([(0, 10, b"a"), (5, 10, b"b")], [(0, 10, b"x")], 0, 10) == (5, 15)
    assert score([(0, 20, b"a")], [(0, 20, b"y")], 4, 17) == (0, 13)
    assert score([(0, 10, b"a")], [], 0, 10) == (10, 10)
    with (BASE / "evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv").open() as stream:
        old = {
            (r["dataset"], r["condition"]): r for r in csv.DictReader(stream) if r["model"] == "nemotron"
        }
    cells = []
    for ds, targets in TARGETS.items():
        for latency, target in zip(LATENCIES, targets):
            r = old[ds, latency + " s"]
            metric = json.loads(r["metrics"])["DER_percent"]
            assert float(metric["paper"]) == target
            cell = dict(
                dataset=ds,
                latency_s=latency,
                paper_DER=target,
                strict_tolerance_pp=0.1,
                practical_tolerance_pp=0.5,
            )
            if ds not in N:
                cell.update(status="missing full licensed inputs")
            else:
                results = [measure(f, N[ds]) for f in sources(metric, ds, latency)]
                measured = [item[0] for item in results]
                for item, side in zip(measured, ("A", "B")):
                    item["difference_from_logged_pp"] = item["DER"] - float(metric[side])
                    item["difference_from_paper_pp"] = item["DER"] - target
                    assert abs(item["difference_from_logged_pp"]) < 0.00005, (ds, latency, side, item)
                max_delta = max(abs(i["difference_from_paper_pp"]) for i in measured)
                cell.update(
                    measured=measured,
                    per_recording_stack_envelope=stack_sensitivity(results),
                    both_within_strict_DER=max_delta <= 0.1,
                    both_within_practical_DER=max_delta <= 0.5,
                    status="author mix unverified"
                    if ds in ("AliMeeting Test Near", "NOTSOFAR1 MHM")
                    else "public input protocol",
                )
            cells.append(cell)
    out = HERE / "nemotron-table1.json"
    pending = out.with_suffix(".pending")
    pending.write_text(json.dumps(cells, indent=2) + "\n")
    pending.replace(out)


if __name__ == "__main__":
    main()
