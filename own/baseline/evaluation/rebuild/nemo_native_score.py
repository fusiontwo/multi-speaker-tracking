"""Check the author AMI RTTMs independently against dscore on the same UEM."""

from evaluation.rebuild.benchmark import registered_ids

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from evaluation.io import digest


def count_strata(records, runs, inputs):
    from collections import defaultdict
    from evaluation.metrics import diarization
    from evaluation.rebuild.score import interval_ratio

    def turns(path, sid):
        segments = []
        for l in path.read_text().splitlines():
            if not l.strip():
                continue
            _, identity, _, start, length, _, _, spk, *_ = l.split()
            if identity != sid:
                raise ValueError(path)
            segments.append(
                dict(start=float(start), end=float(start) + float(length), speaker=spk)
            )
        return segments

    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for row in records:
        ref = Path(row["rttm_filepath"])
        sid = ref.stem
        meta = inputs[sid]
        regions = [
            [float(x) for x in l.split()[2:4]]
            for l in Path(row["uem_filepath"]).read_text().splitlines()
            if l.strip()
        ]
        result = diarization(
            turns(ref, sid), turns(runs / "rttm" / ref.name, sid), regions
        )
        n = meta["speakers"]
        if not 3 <= n <= 7:
            raise ValueError("Unexpected reference count")
        for group in ("3–4" if n <= 4 else "5–7", "all"):
            t = groups[group][meta["meeting"]]
            t["number"] += 1
            t["den"] += result["reference_speaker_seconds"]
            t["er"] += sum(
                result[k]
                for k in ("miss_seconds", "false_alarm_seconds", "confusion_seconds")
            )
            t["count_error"] += result["count_absolute_error"]
            t["count_correct"] += result["exact_count"]
    return {
        k: dict(
            device_recordings=int(sum(t["number"] for t in g.values())),
            meetings=len(g),
            DER=interval_ratio(list(g.values()), "er", "den"),
            SCA=interval_ratio(list(g.values()), "count_correct", "number"),
            MAE=interval_ratio(list(g.values()), "count_error", "number"),
        )
        for k, g in groups.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "runs", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument(
        "--expected",
        type=int,
        default=16,
        help="Number of distinct evaluation device recordings in the released split",
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--groups",
        type=Path,
        help="Verified NOTSOFAR single-channel input receipt for pooled speaker-count strata",
    )
    inputs.add_argument("--input-roster", type=Path, help="Source-checked extended benchmark input inventory")
    a = parser.parse_args()
    rows = [json.loads(x) for x in a.manifest.read_text().splitlines()]
    refs = [Path(r["rttm_filepath"]) for r in rows]
    regions = [Path(r["uem_filepath"]) for r in rows]
    predictions = [a.runs / "rttm" / r.name for r in refs]
    log = (a.runs / "author.log").read_text()
    expected_ids = set(json.loads(a.groups.read_text())["records"]) if a.groups else registered_ids("ami")
    if a.input_roster:
        roster = json.loads(a.input_roster.read_text())
        expected_ids = set(roster["recordings"])
        if digest(a.manifest) != roster["manifest_sha256"]:
            raise ValueError("Input list changed")
        for row in rows:
            meta = roster["recordings"][Path(row["rttm_filepath"]).stem]
            for field in ("audio_filepath","rttm_filepath","uem_filepath"):
                if digest(row[field]) != meta[field]:
                    raise ValueError(f"Changed {field}")
    if (
        {p.stem for p in refs} != expected_ids
        or len(rows) != a.expected
        or len(set(x.stem for x in refs)) != a.expected
        or "Exit status: 0" not in log
    ):
        raise ValueError("Expected a successful whole-test native run")
    with TemporaryDirectory() as temp:
        files = []
        for label, parts in [
            ("r.rttm", refs),
            ("h.rttm", predictions),
            ("r.uem", regions),
        ]:
            name = Path(temp) / label
            name.write_text("".join(p.read_text().rstrip() + "\n" for p in parts))
            files.append(str(name))
        run = subprocess.run(
            [
                sys.executable,
                "vendor/dscore/score.py",
                "-r",
                files[0],
                "-s",
                files[1],
                "-u",
                files[2],
                "--collar",
                "0",
                "--n_digits",
                "4",
            ],
            text=True,
            check=True,
            capture_output=True,
        )
    overall = next(line for line in run.stdout.splitlines() if "OVERALL" in line)
    der = float(overall.split("***")[-1].split()[0])
    stats = re.search(
        r"DER: ([\d.]+) \| Spk\. Count Acc\. ([\d.]+) \| Spk\. Count MAE: ([\d.]+)", log
    )
    profiler = re.search(
        r"audio=([\d.]+)s, model_forward=([\d.]+)s \(RTF=([\d.]+)", log
    )
    app = dict(
        native_der=float(stats[1]),
        speaker_count_accuracy=float(stats[2]),
        speaker_count_mae=float(stats[3]),
        audio_seconds=float(profiler[1]),
        forward_seconds=float(profiler[2]),
        forward_rtf=float(profiler[3]),
        peak_process_rss_kib=int(
            re.search(r"Maximum resident set size \(kbytes\): (\d+)", log)[1]
        ),
        dscore_DER_percent=der,
        independent_score=run.stdout,
        hypothesis_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in predictions
        },
    )
    if a.groups:
        app["by_speaker_count"] = count_strata(
            rows, a.runs, json.loads(a.groups.read_text())["records"]
        )
    a.output.write_text(json.dumps(app, indent=1))


if __name__ == "__main__":
    main()
