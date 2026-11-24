"""Control microphone diversity at the input of the released DOVER-Lap algorithm."""

import argparse
import contextlib
import io
import re
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from baselines.dover_lap.run import SOURCE
from evaluation.intervals import by_speaker, duration, intersect
from evaluation.metrics import diarization
from evaluation.rebuild.score import interval_ratio, score_activity


def vote(sid, records, tmp, label):
    from dover_lap.dover_lap import main as combine

    inputs = []
    for i, r in enumerate(records):
        path = tmp / f"ch{i}.rttm"
        path.write_text(
            "".join(
                f"SPEAKER {sid} 1 {s['start']:.6f} {s['end'] - s['start']:.6f} <NA> <NA> {s['speaker']} <NA> <NA>\n"
                for s in r["segments"]
            )
        )
        inputs.append(str(path))
    dst = tmp / (label + ".rttm")
    start = time.perf_counter()
    with contextlib.redirect_stderr(io.StringIO()):
        combine(
            ["--random-seed", "0", "--label-mapping", "hungarian", str(dst), *inputs],
            standalone_mode=False,
        )
    elapsed = time.perf_counter() - start
    turns = []
    for line in dst.read_text().splitlines():
        _, _, _, onset, length, _, _, speaker, *_ = line.split()
        turns.append(
            dict(start=float(onset), end=float(onset) + float(length), speaker=speaker)
        )
    return dict(segments=turns, fusion_seconds=elapsed)


def events(ref, segments):
    rr = by_speaker(ref["reference"], ref["uem"])
    hh = by_speaker(segments, ref["uem"])
    mapping = diarization(ref["reference"], segments, ref["uem"])["mapping"]
    assigned = {r: hh[h] for h, r in mapping.items()}
    misses = {}
    for speaker, turns in rr.items():
        for i, (lo, hi) in enumerate(turns):
            if i == 0 and lo >= 30:
                kind = "first"
            elif i and lo - turns[i - 1][1] >= 30:
                kind = "return"
            else:
                continue
            window = [[lo, min(lo + 2, hi)]]
            misses[(kind, speaker, lo)] = (
                duration(intersect(window, assigned.get(speaker, [])))
                < duration(window) * 0.5
            )
    return misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["manifest", "roster", "inputs", "runs", "output"]:
        parser.add_argument(key, type=Path)
    parser.add_argument("--mean", type=Path)
    parser.add_argument("--steered", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(SOURCE))
    args.runs.mkdir(exist_ok=True, parents=True)
    ids = {r["session"] for r in json.loads(args.roster.read_text())}
    sessions = {
        r["session"]: r
        for r in map(json.loads, args.manifest.open())
        if r["dataset"] == "notsofar" and r["split"] == "test" and r["session"] in ids
    }
    if len(sessions) != 80:
        raise ValueError("Missing test meetings")
    output = {}
    for sid, s in sorted(sessions.items()):
        records = [
            json.loads((args.inputs / f"{sid}_ch{i}.json").read_text())
            for i in range(7)
        ]
        rock = json.loads((args.inputs / f"{sid}_rockfall.json").read_text())
        orig = records[0]
        ref = dict(
            reference=s["utterances"], uem=s["uem"], duration=orig["input_seconds"]
        )
        arms = {"ch0": orig, "rockfall": rock}
        with TemporaryDirectory() as td:
            # Repeated-channel inputs control for smoothing and RTTM voting alone.
            for name, idx in [
                ("copy7", [0] * 7),
                ("three", [0, 2, 4]),
                ("seven", list(range(7))),
            ]:
                group = [records[i] for i in idx]
                v = vote(sid, group, Path(td), name)
                arms[name] = (
                    orig
                    | v
                    | dict(
                        inference_seconds=sum(
                            records[i]["inference_seconds"] for i in set(idx)
                        )
                        + v["fusion_seconds"]
                    )
                )
        for name, folder in [("mean", args.mean), ("steered", args.steered)]:
            if folder:
                arms[name] = json.loads((folder / (sid + ".json")).read_text())
        stats = {k: score_activity(ref, r) for k, r in arms.items()}
        for k, r in arms.items():
            if "fusion_seconds" in r:
                stats[k]["fusion_seconds"] = r["fusion_seconds"]
        baseline = events(ref, orig["segments"])
        combined = events(ref, arms["seven"]["segments"])
        transitions = {
            kind: {
                "rescued": sum(
                    v and not combined[k] for k, v in baseline.items() if k[0] == kind
                ),
                "new_miss": sum(
                    not v and combined[k] for k, v in baseline.items() if k[0] == kind
                ),
                "events": sum(k[0] == kind for k in baseline),
            }
            for kind in ("first", "return")
        }
        (args.runs / (sid + ".json")).write_text(
            json.dumps(
                {
                    k: {
                        "segments": r["segments"],
                        "fusion_seconds": r["fusion_seconds"],
                    }
                    for k, r in arms.items()
                    if "fusion_seconds" in r
                }
            )
        )
        output[sid] = dict(
            scores=stats,
            events=transitions,
            room=s["metadata"]["Room"],
            tags=s["metadata"].get("Hashtags", ""),
        )
    arms = list(next(iter(output.values()))["scores"])
    summary = {}
    for k in arms:
        rr = [v["scores"][k] for v in output.values()]
        summary[k] = dict(
            der=interval_ratio(rr, "all_errors", "all_ref"),
            rtf=sum(r["seconds"] for r in rr) / sum(r["duration"] for r in rr),
        )
    comparisons = {}
    pairs = [
        ("ch0", "seven"),
        ("copy7", "seven"),
        ("three", "seven"),
        ("ch0", "three"),
        ("ch0", "rockfall"),
        ("rockfall", "seven"),
    ]
    if args.mean:
        pairs.extend([("ch0", "mean"), ("mean", "seven")])
    if args.steered:
        pairs.extend([("ch0", "steered"), ("steered", "seven")])
    if args.mean and args.steered:
        pairs.append(("mean", "steered"))
    room_intervals = {}
    for a, b in pairs:
        rr = [
            {
                "delta": v["scores"][b]["all_errors"] - v["scores"][a]["all_errors"],
                "den": v["scores"][a]["all_ref"],
                "room": v["room"],
            }
            for v in output.values()
        ]
        name = f"{b}_minus_{a}"
        comparisons[name] = interval_ratio(rr, "delta", "den")
        by_room = [
            {k: sum(r[k] for r in rr if r["room"] == room) for k in ("delta", "den")}
            for room in sorted({r["room"] for r in rr})
        ]
        room_intervals[name] = interval_ratio(by_room, "delta", "den")
    tagged = {}
    for tag in (
        "WalkAndTalk",
        "LeaveAndJoin",
        "MoveInSeat",
        "TalkNearWhiteboard",
        "TransientNoise",
    ):
        subset = [
            r
            for r in output.values()
            if tag in re.findall(r"#([A-Za-z0-9]+)", r["tags"])
        ]
        if not subset:
            continue
        tagged[tag] = dict(
            meetings=len(subset),
            rooms=len({r["room"] for r in subset}),
            der={
                arm: sum(r["scores"][arm]["all_errors"] for r in subset)
                / sum(r["scores"][arm]["all_ref"] for r in subset)
                for arm in arms
            },
        )
    args.output.write_text(
        json.dumps(
            dict(
                sessions=output,
                summary=summary,
                contrasts=comparisons,
                room_bootstrap=room_intervals,
                tagged_meetings=tagged,
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
