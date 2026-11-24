"""Cross-score the original AMI roster with pyannote.metrics on native interval boundaries."""

import argparse
from collections import defaultdict
from importlib.metadata import version
import json
from pathlib import Path

from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

from evaluation.io import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reference", nargs="+", required=True, type=Path)
    p.add_argument("--uem", nargs="+", required=True, type=Path)
    a = p.parse_args()
    ids = set(json.loads(Path("configs/ami_test_roster.json").read_text())["sessions"])
    if {f.stem for f in a.predictions.glob("*.json")} != ids:
        raise ValueError("Incomplete AMI predictions")
    refs = defaultdict(Annotation)
    regions = defaultdict(Timeline)
    for file in a.reference:
        for i, line in enumerate(file.read_text().splitlines()):
            if line.strip():
                f = line.split()
                refs[f[1]][
                    Segment(float(f[3]), float(f[3]) + float(f[4])), (str(file), i)
                ] = f[7]
    for file in a.uem:
        for line in file.read_text().splitlines():
            if line.strip():
                sid, _, begin, end = line.split()
                regions[sid].add(Segment(float(begin), float(end)))
    if set(refs) != ids or set(regions) != ids:
        raise ValueError("Incomplete or unexpected AMI RTTM/UEM")
    der = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    jer = JaccardErrorRate(collar=0.0, skip_overlap=False)
    rows = {}
    for sid in sorted(ids):
        refs[sid].uri = sid
        hyp = Annotation(uri=sid)
        file = a.predictions / (sid + ".json")
        result = json.loads(file.read_text())
        if result.get("session", sid) != sid or (
            "audio" in result and Path(result["audio"]).stem != sid
        ):
            raise ValueError(f"Wrong recording in {file}")
        for i, seg in enumerate(result["segments"]):
            hyp[Segment(seg["start"], seg["end"]), i] = seg["speaker"]
        args = dict(
            reference=refs[sid], hypothesis=hyp, uem=regions[sid], detailed=True
        )
        rows[sid] = dict(
            prediction_sha256=digest(file), DER=der(**args), JER=jer(**args)
        )
    report = dict(
        complete=True,
        cohort=len(rows),
        pyannote_metrics=version("pyannote.metrics"),
        collar=0.0,
        skip_overlap=False,
        DER=float(abs(der)),
        JER=float(abs(jer)),
        reference_sha256=sorted(digest(p) for p in a.reference),
        uem_sha256=sorted(digest(p) for p in a.uem),
        sessions=rows,
    )
    with a.output.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
