"""Measure onset-to-available correct-slot activity from live Nemotron emissions."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.intervals import by_speaker, intersect
from evaluation.metrics import diarization
from evaluation.rebuild.score import interval_ratio


def onset_events(trace, reference, uem, seconds):
    period = trace["frame_seconds"]
    if not np.isclose(period, 0.01):
        raise ValueError("Expected 10 ms native frames")
    frame_ranges = trace["active_frame_ranges"]
    regions = intersect(uem, [[0, seconds]])
    hypothesis = [
        dict(start=a * period, end=b * period, speaker=slot)
        for slot, ranges in frame_ranges.items()
        for a, b in ranges
    ]
    score = diarization(reference, hypothesis, regions)
    match = {speaker: slot for slot, speaker in score["mapping"].items()}
    ready = np.full(trace["blocks"][-1]["end"], np.nan)
    for block in trace["blocks"]:
        ready[block["first"] : block["end"]] = block["ready"]
    if not np.isfinite(ready).all() or np.any(np.diff(ready) < 0):
        raise ValueError("Unordered or missing frame release")
    events = []
    stable = int(np.ceil(0.08 / period))
    for speaker, intervals in by_speaker(reference, regions).items():
        for index, (on, off) in enumerate(intervals):
            if not any(a <= on and on + 2 <= b for a, b in regions):
                continue
            first = int(np.ceil(on / period - 0.5))
            stop = int(np.ceil(min(on + 2, off) / period - 0.5))
            slot = match.get(speaker)
            delay = None
            for start, end in frame_ranges.get(slot, []):
                last = max(start, first) + stable - 1
                if last < min(end, stop):
                    delay = float(ready[last] - on)
                    break
            gap = on - intervals[index - 1][1] if index else None
            group = (
                "late_first"
                if index == 0 and on >= 30
                else (
                    "first"
                    if index == 0
                    else "long_return"
                    if gap >= 30
                    else "short_return"
                )
            )
            events.append(
                dict(
                    speaker=speaker,
                    onset=on,
                    end=off,
                    kind=group,
                    preceding_silence=gap,
                    assigned_slot=slot,
                    delay=delay,
                )
            )
    return events, score["DER"]


def first_deadlines(events):
    deadlines = np.arange(0.5, 2.51, 0.1)
    rows = list(events.values())
    samples = np.random.default_rng(20261123).integers(
        len(rows), size=(5000, len(rows))
    )
    rates = {}
    distributions = {}
    for kind in ("first", "late_first"):
        counts = []
        for meeting in rows:
            turns = [e["delay"] for e in meeting if e["kind"] == kind]
            counts.append(
                [len(turns)]
                + [sum(x is not None and x <= t for x in turns) for t in deadlines]
            )
        counts = np.array(counts)
        boot = counts[samples].sum(axis=1)
        if (boot[:, 0] == 0).any():
            raise ValueError(
                "Insufficient first appearances for the registered interval"
            )
        distributions[kind] = boot[:, 1:] / boot[:, :1]
        totals = counts.sum(axis=0)
        rates[kind] = totals[1:] / totals[0]
    rates["late_minus_early"] = rates["late_first"] - rates["first"]
    distributions["late_minus_early"] = (
        distributions["late_first"] - distributions["first"]
    )
    return {
        kind: [
            dict(seconds=round(float(t), 1), estimate=float(m), ci95=ci.tolist())
            for t, m, ci in zip(
                deadlines,
                means,
                np.quantile(distributions[kind], [0.025, 0.975], axis=0).T,
            )
        ]
        for kind, means in rates.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "trace", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run = json.loads(args.trace.read_text())
    meetings = {
        s["session"]: s
        for s in map(json.loads, args.manifest.open())
        if s["dataset"] == "notsofar" and s["split"] == "test"
    }
    events, ders = {}, {}
    for sid, trace in run["sessions"].items():
        session = meetings[sid]
        events[sid], ders[sid] = onset_events(
            trace, session["utterances"], session["uem"], run["seconds_per_meeting"]
        )
    if len(events) != 80:
        raise ValueError("Expected the official 80 held-out meetings")
    summary = {}
    for label in ("all", "first", "late_first", "short_return", "long_return"):
        meetings_counts, delays = [], []
        for turns in events.values():
            subset = [e["delay"] for e in turns if label == "all" or e["kind"] == label]
            observed = [t for t in subset if t is not None]
            delays.extend(observed)
            meetings_counts.append(
                dict(
                    events=len(subset),
                    detected=len(observed),
                    within_1s=sum(t <= 1 for t in observed),
                    within_2s=sum(t <= 2 for t in observed),
                )
            )
        summary[label] = {
            k: interval_ratio(meetings_counts, k, "events")
            for k in ("detected", "within_1s", "within_2s")
        }
        summary[label]["median_delay_detected"] = (
            float(np.median(delays)) if delays else None
        )
        summary[label]["p95_delay_detected"] = (
            float(np.quantile(delays, 0.95)) if delays else None
        )
        summary[label]["totals"] = {
            key: sum(row[key] for row in meetings_counts) for key in meetings_counts[0]
        }
        summary[label]["contributing_meetings"] = sum(
            r["events"] > 0 for r in meetings_counts
        )
    args.output.write_text(
        json.dumps(
            dict(
                definition="first 8 consecutive 10ms frame centers in the same reference turn and first 2s, matching anonymous slot posterior >=0.5 as originally emitted; delay from turn onset until their last frame is published",
                identity="one optimal permutation per 60s excerpt solely for scoring; identity delay is optimistic about knowing the recording-local name",
                censoring="onsets with less than 2s of UEM left excluded; short turns and unassigned speakers retained. Conditional delay quantiles exclude misses, while deadline success uses every eligible onset",
                runtime="measured CPU push, deterministic replay of packet arrival at 100ms and serial backlog; host load affects latency",
                summary=summary,
                first_appearance_deadlines=first_deadlines(events),
                events=events,
                per_minute_posterior_der=ders,
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
