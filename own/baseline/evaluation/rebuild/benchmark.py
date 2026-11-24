"""Score complete official cohorts with RTTM, UEM and the installed dscore checkout."""

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.metrics import diarization


AMI_TEST = Path(__file__).resolve().parents[2] / "configs/ami_test_roster.json"


def registered_ids(dataset):
    path = AMI_TEST.with_name(f"{dataset}_test_roster.json")
    return set(json.loads(path.read_text())["sessions"])


def select_sessions(roster, gold, uem, predictions, allow_subset=False):
    expected = roster["sessions"]
    if (
        not expected
        or not all(isinstance(s, str) and s for s in expected)
        or len(set(expected)) != len(expected)
    ):
        raise ValueError("The registered roster must contain distinct recording IDs")
    missing = {
        k: sorted(set(expected) - set(values))
        for k, values in (
            ("reference", gold),
            ("uem", uem),
            ("prediction", predictions),
        )
    }
    ids = sorted(set(expected).intersection(gold, uem, predictions))
    if not ids or (any(missing.values()) and not allow_subset):
        raise ValueError(
            f"Incomplete {roster.get('dataset', 'registered')} benchmark: {missing}"
        )
    return ids, missing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reference", type=Path, nargs="+", required=True)
    p.add_argument("--uem", type=Path, nargs="+", required=True)
    p.add_argument("--allow-subset", action="store_true")
    p.add_argument(
        "--roster",
        type=Path,
        default=AMI_TEST,
        help="Independent release roster JSON with a sessions list (default: AMI test)",
    )
    p.add_argument(
        "--collar",
        type=float,
        default=0.0,
        help="Seconds on either side of each reference boundary",
    )
    a = p.parse_args()
    if a.collar < 0:
        p.error("Collar must be nonnegative")
    gold = defaultdict(list)
    uem = defaultdict(list)
    for path in a.reference:
        if path.name.endswith(".jsonl.gz"):
            with gzip.open(path, "rt") as source:
                for line in source:
                    segment = json.loads(line)
                    gold[segment["recording_id"]].append(
                        {
                            "speaker": segment["speaker"],
                            "start": segment["start"],
                            "end": segment["start"] + segment["duration"],
                        }
                    )
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                _, sid, _, start, length, _, _, speaker, *_ = line.split()
                gold[sid].append(
                    {
                        "speaker": speaker,
                        "start": float(start),
                        "end": float(start) + float(length),
                    }
                )
    for path in a.uem:
        for line in path.read_text().splitlines():
            if line.strip():
                sid, _, start, end = line.split()
                uem[sid].append([float(start), float(end)])
    roster = json.loads(a.roster.read_text())
    ids, missing = select_sessions(
        roster,
        gold,
        uem,
        {p.stem for p in a.predictions.glob("*.json")},
        a.allow_subset,
    )
    rows = {}
    allref = []
    allhyp = []
    allregions = []
    for sid in ids:
        rec = json.loads((a.predictions / (sid + ".json")).read_text())
        if "audio" in rec and Path(rec["audio"]).stem != sid:
            raise ValueError(f"Prediction audio ID differs from filename for {sid}")
        pred = rec["segments"]
        rows[sid] = diarization(gold[sid], pred, uem[sid], collar=a.collar)
        rows[sid].update(
            rtf=rec["rtf"],
            duration=rec["input_seconds"],
            seconds=rec["inference_seconds"],
        )
        for segs, dst in [(gold[sid], allref), (pred, allhyp)]:
            dst.extend(
                f"SPEAKER {sid} 1 {r['start']:.6f} {r['end'] - r['start']:.6f} <NA> <NA> {r['speaker']} <NA> <NA>\n"
                for r in segs
                if r["end"] > r["start"]
            )
        allregions.extend(f"{sid} 1 {lo:.6f} {hi:.6f}\n" for lo, hi in uem[sid])
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ref = tmp / "r.rttm"
        hyp = tmp / "h.rttm"
        region = tmp / "r.uem"
        ref.write_text("".join(allref))
        hyp.write_text("".join(allhyp))
        region.write_text("".join(allregions))
        cmd = [
            sys.executable,
            "vendor/dscore/score.py",
            "-r",
            str(ref),
            "-s",
            str(hyp),
            "-u",
            str(region),
            "--collar",
            str(a.collar),
            "--n_digits",
            "4",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        official = proc.stdout
    nums = {
        k: sum(v[k] for v in rows.values())
        for k in [
            "reference_speaker_seconds",
            "miss_seconds",
            "false_alarm_seconds",
            "confusion_seconds",
            "duration",
            "seconds",
        ]
    }
    der = (
        sum(
            nums[k]
            for k in ["miss_seconds", "false_alarm_seconds", "confusion_seconds"]
        )
        / nums["reference_speaker_seconds"]
    )
    overall = next(l for l in official.splitlines() if "*** OVERALL ***" in l)
    official_der = float(overall.split("*** OVERALL ***", 1)[1].split()[0])
    a.output.write_text(
        json.dumps(
            dict(
                sessions=rows,
                cohort=len(ids),
                complete=not any(missing.values()),
                expected_sessions=roster["sessions"],
                missing=missing,
                roster_sha256=hashlib.sha256(a.roster.read_bytes()).hexdigest(),
                DER=der,
                collar_seconds=a.collar,
                mean_absolute_count_error=sum(
                    r["count_absolute_error"] for r in rows.values()
                )
                / len(rows),
                dscore_DER_percent=official_der,
                inputs={
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in a.reference + a.uem
                },
                dscore=official,
                rtf=nums["seconds"] / nums["duration"],
                **nums,
            ),
            indent=1,
        )
    )
    print(len(ids), round(100 * der, 3), official_der)


if __name__ == "__main__":
    main()
