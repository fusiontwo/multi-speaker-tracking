"""Score both published spatial branches and the matched mono input on every excerpt."""

import argparse
import json
from pathlib import Path

from evaluation.rebuild.microphone_consensus import events
from evaluation.rebuild.score import interval_ratio, score_activity
from evaluation.rebuild.spatial_identity import cohort

ARMS = ("mono", "spatial", "joint")


def corpus_scores(rows, independent):
    data = list(rows.values())
    report = {}
    for arm in ARMS:
        items = [row[arm] for row in data]
        summary = interval_ratio(items, "all_errors", "all_ref")
        if not independent:
            summary["ci95"] = None
        costs = {}
        for method in sorted({r["implementation"] for r in items}):
            group = [r for r in items if r["implementation"] == method]
            costs[method] = dict(
                completed=len(group),
                measured_seconds=sum(r["seconds"] for r in group),
                audio_seconds=sum(r["duration"] for r in group),
            )
        report[arm] = dict(
            der=summary,
            implementations=costs,
            failures=sum(bool(row["failure"]) for row in items),
            empty_without_exception=sum(
                row["empty_output"] and not row["failure"] for row in items
            ),
            inference_seconds=sum(row["seconds"] for row in items),
            audio_seconds=sum(row["duration"] for row in items),
            peak_rss_kib=max(
                (row["rss_kib"] for row in items if row["rss_kib"]), default=None
            ),
            miss_seconds=sum(row["miss_seconds"] for row in items),
            false_alarm_seconds=sum(row["false_alarm_seconds"] for row in items),
            confusion_seconds=sum(row["confusion_seconds"] for row in items),
        )
    for left, right in (("joint", "spatial"), ("joint", "mono"), ("spatial", "mono")):
        for group, subset in (
            ("all", data),
            (
                "author_completed",
                [
                    r
                    for r in data
                    if all(
                        r[a]["implementation"] != "prefix_search" for a in (left, right)
                    )
                ],
            ),
            (
                "paired_success",
                [r for r in data if not r[left]["failure"] and not r[right]["failure"]],
            ),
        ):
            if not subset:
                continue
            pair = [
                dict(
                    change=r[left]["all_errors"] - r[right]["all_errors"],
                    reference=r[left]["all_ref"],
                )
                for r in subset
            ]
            result = interval_ratio(pair, "change", "reference")
            if not independent:
                result["ci95"] = None
            report[f"{left}_minus_{right}_{group}"] = result
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "roster", "mono", "spatial", "output"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--equivalent",
        type=Path,
        help="Separately measured exact search replay when a release run is still incomplete",
    )
    a = p.parse_args()
    overlap_checks = {}
    rows = {"libricss": {}, "notsofar": {}}
    event_rows = {name: [] for name in rows}
    for sid, (s, rec) in cohort(a.manifest, a.roster):
        regions = [
            [max(x, 0), min(y, 180)]
            for x, y in (s["uem"] or [[0, 180]])
            if max(x, 0) < min(y, 180)
        ]
        if not regions:
            raise ValueError(f"No evaluation time for {sid}")
        ref = dict(uem=regions, reference=s["utterances"], duration=180)
        record = {}
        missed = {}
        for arm in ARMS:
            path = (
                a.mono / (sid + ".json")
                if arm == "mono"
                else a.spatial / (sid + "_" + arm + ".json")
            )
            method = "mono_acoustic" if arm == "mono" else "original"
            if a.equivalent and arm != "mono":
                alternative = a.equivalent / path.name
                if alternative.exists() and path.exists():
                    native, optimized = (
                        json.loads(f.read_text()) for f in (path, alternative)
                    )
                    keys = (
                        "input_pcm_f32_sha256",
                        "segments",
                        "estimated_count",
                        "failure",
                    )
                    if any(native.get(k) != optimized.get(k) for k in keys):
                        raise ValueError(f"Implementation discrepancy: {sid}/{arm}")
                    overlap_checks[path.name] = len(native.get("segments", []))
                if not path.exists() and alternative.exists():
                    method = "prefix_search"
                    path = alternative
            pred = json.loads(path.read_text())
            failure = pred.get("failure")
            if failure:
                pred = dict(
                    segments=[],
                    inference_seconds=pred["inference_seconds"],
                    input_seconds=180,
                    peak_rss_kib=None,
                    peak_cuda_allocated_bytes=None,
                )
            if pred["input_seconds"] != 180:
                raise ValueError(f"Inconsistent excerpt for {sid}/{arm}")
            missed[arm] = events(ref, pred["segments"])
            record[arm] = dict(score_activity(ref, pred)) | dict(
                implementation=method,
                source_file=str(path),
                failure=failure,
                empty_output=not bool(pred["segments"]),
                channel_count=1 if arm == "mono" else rec["channels"],
            )
        rows[s["dataset"]][sid] = record
        reference_keys = missed["mono"].keys()
        if any(missed[arm].keys() != reference_keys for arm in ("spatial", "joint")):
            raise ValueError(f"Different reference events for {sid}")
        for key in sorted(reference_keys):
            kind, speaker, onset = key
            event_rows[s["dataset"]].append(
                dict(
                    session=sid,
                    kind=kind,
                    speaker=speaker,
                    onset=onset,
                    missed={arm: missed[arm][key] for arm in ARMS},
                )
            )
    report = {k: corpus_scores(v, k == "notsofar") for k, v in rows.items()}
    a.output.write_text(
        json.dumps(
            dict(
                unit="first 180 seconds of each recording, UEM clipped to the excerpt, overlap included, collar 0",
                failure_policy="all planned meetings, upstream failure produces empty activity; paired-success contrasts also reported",
                uncertainty="NOTSOFAR meeting pairs, 5000 bootstrap draws. LibriCSS conditions share the same session 0; no cross-meeting CI",
                exact_replay_comparisons=overlap_checks,
                summary=report,
                meetings=rows,
                onset_events=event_rows,
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
