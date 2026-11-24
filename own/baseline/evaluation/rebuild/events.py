"""Measure how many gold insertion/reappearance events all three offline diarizers miss."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from evaluation.metrics import diarization
from evaluation.intervals import by_speaker, duration, intersect
from evaluation.rebuild.score import interval_ratio


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "results", "scores", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--models", nargs="+", default=["community1", "diarizen", "nemotron_offline"]
    )
    a = p.parse_args()
    scores = json.loads(a.scores.read_text())
    models = a.models
    meetings = {}
    events = []
    for sid in scores["nemotron_offline"]["sessions"]:
        ref = json.loads((a.cohort / (sid + ".json")).read_text())
        rr = by_speaker(ref["reference"], ref["uem"])
        bymodel = []
        for m in models:
            hyp = json.loads((a.results / m / (sid + ".json")).read_text())
            hh = by_speaker(hyp["segments"], ref["uem"])
            mapping = diarization(ref["reference"], hyp["segments"], ref["uem"])[
                "mapping"
            ]
            bymodel.append({r: hh[h] for h, r in mapping.items()})
        counts = defaultdict(int)
        for spk, intervals in rr.items():
            for i, (lo, hi) in enumerate(intervals):
                if i == 0 and lo >= 30:
                    k = "insertion"
                elif i > 0 and lo - intervals[i - 1][1] >= 30:
                    k = "reappearance"
                else:
                    continue
                win = [[lo, min(lo + 2, hi)]]
                miss = [
                    duration(intersect(win, model.get(spk, []))) < 0.5 * duration(win)
                    for model in bymodel
                ]
                counts[k + "_n"] += 1
                counts[k + "_all"] += int(all(miss))
                counts[k + "_any"] += int(any(miss))
                events.append(
                    dict(
                        session=sid,
                        speaker=spk,
                        onset=lo,
                        kind=k,
                        missed_by=[m for m, b in zip(models, miss) if b],
                    )
                )
        meetings[sid] = counts
    paired = {
        k: interval_ratio(
            list(meetings.values()),
            k.split("_")[0] + "_" + k.split("_")[1],
            k.split("_")[0] + "_n",
        )
        for k in (
            "insertion_all",
            "insertion_any",
            "reappearance_all",
            "reappearance_any",
        )
    }
    a.output.write_text(
        json.dumps(
            dict(models=models, summary=paired, events=events, meetings=meetings),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
