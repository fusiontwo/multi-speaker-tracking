"""Count observed turns and scenario tags without inferring trajectories from speech activity."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import tarfile

from evaluation.intervals import activity_segments, by_speaker
from evaluation.rebuild.additional_data import clock, read_textgrid


def describe(rows, start, end):
    regions = [[start, end]]
    speakers = by_speaker(rows, regions)
    times = Counter()
    for a, b, active in activity_segments(speakers, regions):
        times[len(active)] += b - a
    return dict(
        seconds=end - start,
        speakers=len(speakers),
        seconds_by_simultaneous_count=times,
        first_after_30s=sum(
            bool(v) and v[0][0] >= start + 30 for v in speakers.values()
        ),
        returns_after_30s=sum(
            b[0] - a[1] >= 30 for v in speakers.values() for a, b in zip(v, v[1:])
        ),
    )


def summarize(meetings):
    span = Counter()
    for d in meetings.values():
        span.update(d["seconds_by_simultaneous_count"])
    speech = sum(t for n, t in span.items() if n)
    return dict(
        sessions=len(meetings),
        hours=sum(v["seconds"] for v in meetings.values()) / 3600,
        speakers=Counter(v["speakers"] for v in meetings.values()),
        overlap_fraction_of_speech=sum(t for n, t in span.items() if n >= 2) / speech,
        seconds_by_simultaneous_count=span,
        first_after_30s=sum(v["first_after_30s"] for v in meetings.values()),
        returns_after_30s=sum(v["returns_after_30s"] for v in meetings.values()),
        meetings=meetings,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("ami_rttm", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    refs = json.loads(Path("docs/rebuild/ami_ihm.json").read_text())
    ami = defaultdict(list)
    for line in a.ami_rttm.read_text().splitlines():
        _, sid, _, onset, length, _, _, speaker, *_ = line.split()
        ami[sid].append(
            dict(start=float(onset), end=float(onset) + float(length), speaker=speaker)
        )
    sets = {
        "AMI IHM test": summarize(
            {
                r["session"]: describe(ami[r["session"]], 0, r["frames"] / 16000)
                for r in refs
            }
        )
    }
    aishell = json.loads(Path("docs/rebuild/aishell4_receipt.json").read_text())
    meetings = {}
    for f in aishell["files"]:
        if f["file"].endswith(".flac"):
            sid = Path(f["file"]).stem
            meetings[sid] = describe(
                read_textgrid(
                    Path("data_external/aishell4/test/TextGrid") / (sid + ".TextGrid")
                ),
                0,
                f["frames"] / 16000,
            )
    sets["AISHELL-4 test"] = summarize(meetings)
    with tarfile.open("data_external/chime6/CHiME6_transcriptions.tar.gz") as z:
        meetings = {}
        for sid in ["S02", "S09"]:
            name = next(n for n in z.getnames() if n.endswith("/dev/" + sid + ".json"))
            turns = [
                dict(
                    start=clock(v["start_time"]),
                    end=clock(v["end_time"]),
                    speaker=v["speaker"],
                )
                for v in json.load(z.extractfile(name))
            ]
            meetings[sid] = describe(turns, 0, max(v["end"] for v in turns))
    sets["CHiME-6 dev through final reference end"] = summarize(meetings)
    conditions = defaultdict(list)
    roster = {
        r["session"]
        for r in json.loads(
            Path("results/metrics/notsofar_challenge_devices/roster.json").read_text()
        )
    }
    for r in map(json.loads, a.manifest.open()):
        if r["dataset"] == "notsofar" and r["session"] in roster:
            for t in re.findall(r"#([A-Za-z0-9]+)", r["metadata"].get("Hashtags", "")):
                conditions[t].append(r["session"])
    a.output.write_text(
        json.dumps(
            dict(distributions=sets, official_notsofar_test_tags=conditions), indent=1
        )
    )


if __name__ == "__main__":
    main()
