"""Score the four-channel Interspeech author recipe on complete LibriCSS recordings."""

from evaluation.rebuild.benchmark import registered_ids

import argparse
import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.io import digest, read_rttm_recording
from evaluation.intervals import activity_segments, by_speaker, merge
from evaluation.rebuild.score import interval_ratio, score_activity

ARMS = {"spatial": "spattial", "embedding": "wo_mm", "refined": "mm"}


def reference(path):
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    spans = []
    for r in rows:
        on = float(r["start_time"])
        off = float(r["end_time"])
        start = int(on * 16000)
        length = int((off - on) * 16000)
        spans.append(
            {
                "speaker": r["speaker"],
                "start": start / 16000,
                "end": (start + length) / 16000,
            }
        )
    return spans


def sum_scores(items, arm):
    parents = defaultdict(lambda: defaultdict(float))
    for item in items:
        for k, v in item[arm].items():
            parents[item["parent"]][k] += v
    summary = {
        "DER": interval_ratio(list(parents.values()), "errors", "ref"),
        "overlap_DER_global_mapping": interval_ratio(
            list(parents.values()), "overlap_errors", "overlap_ref"
        ),
        "recordings": len(items),
    }
    if len(parents) < 2:
        for key in ("DER", "overlap_DER_global_mapping"):
            summary[key]["ci95"] = None
    return summary


def resource_cost(items):
    parents = defaultdict(lambda: {"seconds": 0.0, "duration": 0.0})
    for item in items:
        parent = parents[item["parent"]]
        parent["seconds"] += item["seconds"]
        parent["duration"] += item["duration"]
    ratio = interval_ratio(list(parents.values()), "seconds", "duration")
    if len(parents) < 2:
        ratio["ci95"] = None
    return {
        "recordings": len(items),
        "worker_wall_seconds": sum(r["seconds"] for r in items),
        "audio_seconds": sum(r["duration"] for r in items),
        "real_time_factor": ratio,
        "recordings_slower_than_real_time": sum(
            r["seconds"] > r["duration"] for r in items
        ),
        "maximum_process_rss_kib": max(r["peak_rss_kib"] for r in items),
    }


def paired_difference(items, left, right):
    parents = defaultdict(lambda: defaultdict(float))
    for r in items:
        stats = parents[r["parent"]]
        for key in ("errors", "overlap_errors", "miss", "false_alarm", "confusion"):
            stats[key] += r[left][key] - r[right][key]
        stats["ref"] += r[left]["ref"]
        stats["overlap_ref"] += r[left]["overlap_ref"]
    return {
        key: interval_ratio(list(parents.values()), key, denominator)
        for key, denominator in (
            ("errors", "ref"),
            ("overlap_errors", "overlap_ref"),
            ("miss", "ref"),
            ("false_alarm", "ref"),
            ("confusion", "ref"),
        )
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "results", "out"):
        p.add_argument(k, type=Path)
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--complete", action="store_true")
    scope.add_argument("--condition", choices=("0S", "0L", "OV10", "OV20", "OV30", "OV40"),
                       help="Require every recording of one published ten-meeting condition")
    p.add_argument("--require-blind", action="store_true",
                   help="Check the actual inference database contains only the waveform and empty reference arrays")
    p.add_argument(
        "--repeats",
        type=Path,
        help="Independent predictions to compare with each available matching full recording",
    )
    a = p.parse_args()
    with a.manifest.open() as f:
        data = {
            r["session"]: r for r in map(json.loads, f) if r["dataset"] == "libricss"
        }
    if set(data) != registered_ids("libricss"):
        raise ValueError("Expected the 60 released LibriCSS recordings")
    selected = sorted(s for s in data if (a.results / s / "receipt.json").exists())
    if a.condition:
        roster = {s for s, row in data.items()
                  if Path(row["recordings"][0]["audio_paths"][0]).parents[2].name == a.condition}
        if len(roster) != 10 or not roster.issubset(selected):
            raise ValueError(f"Missing registered recordings in LibriCSS condition {a.condition}")
        selected = sorted(roster)
    if not selected or (a.complete and len(selected) != 60):
        raise ValueError(f"Have {len(selected)} completed full recordings")
    scored, ref_lines, hyp_lines, regions, overlap_regions = {}, [], [], [], []
    repeats = {}
    for index, sid in enumerate(selected):
        # dscore strips filename suffixes in UEM identifiers. LibriCSS IDs
        # contain literal periods, so use the same opaque ID in all three inputs.
        score_id = f"recording_{index:03d}"
        root = a.results / sid
        run = json.loads((root / "receipt.json").read_text())
        if run["session"] != sid or run["channels"] != [1, 3, 4, 6]:
            raise ValueError(root)
        for name, expected in run["rttm_sha256"].items():
            if digest(root / name) != expected:
                raise ValueError(root / name)
        rec = data[sid]["recordings"][0]
        wav = Path(rec["audio_paths"][0])
        if (
            digest(wav) != run["audio_sha256"]
            or digest(root / "database.json") != run["database_sha256"]
        ):
            raise ValueError(f"Input or reference database changed in {sid}")
        if a.require_blind:
            expected_source = {"audio_path": {"observation": str(wav)}, "speaker_id": [],
                               "onset": {"original_source": []}, "num_samples": {"original_source": []}}
            if (run.get("reference_provided_to_evaluator") is not False
                    or json.loads((root/"database.json").read_text()) != {"datasets": {"libricss": {sid: expected_source}}}
                    or (root/"diarization_targets_libricss.rttm").stat().st_size):
                raise ValueError(f"Unexpected reference information in acoustic inference for {sid}")
        if a.repeats and (a.repeats / sid / "receipt.json").is_file():
            repeated = json.loads((a.repeats / sid / "receipt.json").read_text())
            matches = {}
            for arm, label in ARMS.items():
                name = f"diarization_estimates_{label}_libricss.rttm"
                value = digest(a.repeats / sid / name)
                if (value != repeated["rttm_sha256"][name] or repeated["session"] != sid
                        or repeated["audio_sha256"] != run["audio_sha256"] or repeated["channels"] != run["channels"]):
                    raise ValueError(f"Invalid independent prediction for {sid}")
                matches[arm] = value == run["rttm_sha256"][name]
            repeats[sid] = {
                "identical_predictions": matches,
                "seconds": repeated["elapsed_seconds"] if "elapsed_seconds" in repeated else repeated["seconds"],
            }
            if a.require_blind:
                previous = a.repeats / sid
                old_db = previous / "database.json"
                if digest(old_db) != repeated["database_sha256"]:
                    raise ValueError(f"Earlier inference database changed in {sid}")
                previous_input = json.loads(old_db.read_text())["datasets"]["libricss"][sid]
                if previous_input["audio_path"] != expected_source["audio_path"]:
                    raise ValueError(f"Different original audio path in {sid}")
                repeats[sid]["earlier_reference_turns"] = len(previous_input["speaker_id"])
                evidence = {}
                for directory, receipt in ((root,run), (previous,repeated)):
                    evidence[str(directory/"database.json")] = receipt["database_sha256"]
                    evidence[str(directory/"receipt.json")] = digest(directory/"receipt.json")
                    for name, checksum in receipt["rttm_sha256"].items():
                        path = directory/name
                        if digest(path) != checksum:
                            raise ValueError(f"Changed RTTM in paired evaluation: {path}")
                        evidence[str(path)] = checksum
                repeats[sid]["source_files_sha256"] = evidence
        gold = reference(wav.parents[1] / "transcription/meeting_info.txt")
        ref = {"reference": gold, "duration": rec["duration"], "uem": data[sid]["uem"]}
        row = {
            "parent": re.search(r"session(\d+)_", sid)[1],
            "condition": wav.parents[2].name,
            "dscore_id": score_id,
            "split": data[sid]["split"],
            "seconds": run["seconds"],
            "duration": rec["duration"],
            "peak_rss_kib": run["peak_rss_kib"],
        }
        for name, label in ARMS.items():
            rttm = root / f"diarization_estimates_{label}_libricss.rttm"
            turns = read_rttm_recording(rttm, sid)
            stats = score_activity(
                ref,
                {
                    "segments": turns,
                    "inference_seconds": run["seconds"],
                    "input_seconds": rec["duration"],
                    "peak_rss_kib": run["peak_rss_kib"],
                    "peak_cuda_allocated_bytes": None,
                },
            )
            row[name] = {
                "errors": stats["all_errors"],
                "ref": stats["all_ref"],
                "miss": stats["miss_seconds"],
                "false_alarm": stats["false_alarm_seconds"],
                "confusion": stats["confusion_seconds"],
                "overlap_errors": stats["2_errors"] + stats["3_errors"],
                "overlap_ref": stats["2_ref"] + stats["3_ref"],
            }
            if name == "refined":
                for turn in turns:
                    hyp_lines.append(
                        f"SPEAKER {score_id} 1 {turn['start']:.7f} {turn['end'] - turn['start']:.7f} <NA> <NA> {turn['speaker']} <NA> <NA>"
                    )
        for r in gold:
            ref_lines.append(
                f"SPEAKER {score_id} 1 {r['start']:.7f} {r['end'] - r['start']:.7f} <NA> <NA> {r['speaker']} <NA> <NA>"
            )
        regions.extend(
            f"{score_id} 1 {start:.7f} {end:.7f}" for start, end in ref["uem"]
        )
        overlap = merge(
            [
                (start, end)
                for start, end, active in activity_segments(
                    by_speaker(gold, ref["uem"]), ref["uem"]
                )
                if len(active) >= 2
            ]
        )
        overlap_regions.extend(
            f"{score_id} 1 {start:.7f} {end:.7f}" for start, end in overlap
        )
        scored[sid] = row
    with TemporaryDirectory() as tmp:
        paths = [Path(tmp) / n for n in ("r.rttm", "h.rttm", "all.uem")]
        for path, lines in zip(paths, (ref_lines, hyp_lines, regions), strict=True):
            path.write_text("\n".join(lines) + "\n")
        cmd = [
            sys.executable,
            "vendor/dscore/score.py",
            "-r",
            str(paths[0]),
            "-s",
            str(paths[1]),
            "-u",
            str(paths[2]),
            "--collar",
            "0",
            "--n_digits",
            "4",
        ]
        independent = subprocess.run(cmd, text=True, capture_output=True, check=False)
        if independent.returncode:
            raise RuntimeError(independent.stderr or independent.stdout)
        external = independent.stdout
        overlap_external = None
        if overlap_regions:
            paths[2].write_text("\n".join(overlap_regions) + "\n")
            # md-eval infers a whole-recording UEM for RTTM files absent
            # from the supplied map. Omit zero-overlap recordings entirely.
            covered = {region.split()[0] for region in overlap_regions}
            for path, turns in zip(paths[:2], (ref_lines, hyp_lines), strict=True):
                path.write_text(
                    "\n".join(t for t in turns if t.split()[1] in covered) + "\n"
                )
            # Direct RTTM/UEM input preserves sub-millisecond overlaps in the
            # sample-index annotations when md-eval restricts the scoring area.
            restricted = subprocess.run(
                [
                    "perl",
                    "vendor/dscore/scorelib/md-eval-22.pl",
                    "-af",
                    "-r",
                    str(paths[0]),
                    "-s",
                    str(paths[1]),
                    "-u",
                    str(paths[2]),
                    "-c",
                    "0",
                ],
                text=True,
                capture_output=True,
            )
            if restricted.returncode:
                raise RuntimeError(restricted.stderr or restricted.stdout)
            overlap_external = restricted.stdout
            total = overlap_external.rsplit("for ALL ***", 1)[-1]
            scored_time = re.search(r"SCORED SPEAKER TIME\s*=\s*([\d.]+)", total)
            expected = sum(r["refined"]["overlap_ref"] for r in scored.values())
            if not scored_time or abs(float(scored_time[1]) - expected) > 0.001:
                raise ValueError(
                    "Overlap-only scorer used a different reference duration"
                )
    groups = {"all": list(scored.values())}
    for key in ("condition", "split"):
        for val in sorted({r[key] for r in scored.values()}):
            groups[val] = [r for r in scored.values() if r[key] == val]
    summary = {
        k: {arm: sum_scores(items, arm) for arm in ARMS} for k, items in groups.items()
    }
    a.out.write_text(
        json.dumps(
            {
                "unit": "Full recordings, zero collar, overlap included. 95% percentile intervals resample parent session, pooling its six conditions.",
                "reference": "Original meeting_info.txt. Sample indices truncated exactly as in the author's database constructor.",
                "paper": "Table 1: four non-central channels, cACGMM refined 7.17% DER, 9.97% DER in overlap. The separate seven-channel GSS/ASR result is 6.53% cpWER.",
                "paper_DER_percent": {
                    "spatial": 15.80,
                    "embedding": 9.89,
                    "refined": 7.17,
                    "refined_overlap": 9.97,
                    "refined_by_condition": {
                        "0S": 5.87,
                        "0L": 5.90,
                        "OV10": 5.90,
                        "OV20": 7.46,
                        "OV30": 8.16,
                        "OV40": 8.79,
                    },
                    "source": "https://arxiv.org/html/2506.16228v1",
                },
                "completed": len(scored),
                **({"complete_published_condition": a.condition} if a.condition else {}),
                **({"blind_inputs_verified": len(scored)} if a.require_blind else {}),
                "audio_seconds": sum(r["duration"] for r in scored.values()),
                "cumulative_process_seconds": sum(
                    r["seconds"] for r in scored.values()
                ),
                "peak_rss_kib": max(r["peak_rss_kib"] for r in scored.values()),
                "independent_refined_dscore": external,
                "overlap_only_refined_md_eval": overlap_external,
                "overlap_scoring": "The local overlap breakdown uses the full-recording identity map. The supplemental NIST md-eval run uses the original RTTMs with a UEM restricted to two or more reference speakers.",
                "audited_repeats": repeats,
                "summary": summary,
                "runtime_by_group": {
                    label: resource_cost(items) for label, items in groups.items()
                },
                "timing_scope": "Per-worker wall time inside the offline author evaluator. Concurrent workers share the workstation; RTF is throughput, not streaming latency.",
                "paired_stage_changes": {
                    label: {
                        f"{left}_minus_{right}": paired_difference(items, left, right)
                        for left, right in (
                            ("embedding", "spatial"),
                            ("refined", "embedding"),
                        )
                    }
                    for label, items in groups.items()
                    if len({r["parent"] for r in items}) > 1
                },
                "meetings": scored,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
