"""Compare archive and fresh recognition for identical fixed PATSE waveforms."""
import argparse
import json
from pathlib import Path

from evaluation.io import digest


def compare(original, new):
    cuda, cpu = [json.loads(path.read_text()) for path in (original, new)]
    metadata = ("asr_checkpoint_sha256", "config_sha256", "source_references_sha256", "calibration_sha256")
    if (set(cuda["scenes"]) != set(cpu["scenes"]) or len(cpu["scenes"]) != 4
            or any(cuda[k] != cpu[k] for k in metadata)):
        raise ValueError("Different ASR, recording list or references")
    rows = {}
    for sid in sorted(cpu["scenes"]):
        a, b = [run["scenes"][sid]["selected_geometry"]["targets"] for run in (cuda, cpu)]
        if a.keys() != b.keys() or len(a) != 3:
            raise ValueError("Different target roster")
        for key in a:
            if any(a[key][k] != b[key][k] for k in ("wave_sha256", "separator_sha256", "ref")):
                raise ValueError("Different source audio, separator or reference")
            rows[sid+"/"+key] = dict(wave_sha256=a[key]["wave_sha256"], same_words=a[key]["hyp"] == b[key]["hyp"],
                                     hypothesis_words=[len(v[key]["hyp"]) for v in (a,b)])
    return dict(archive_score_sha256=digest(original), fresh_score_sha256=digest(new), recordings=rows,
                same_waveforms=len(rows), same_hypotheses=sum(v["same_words"] for v in rows.values()),
                archive=cuda["scores"]["selected_geometry"], fresh=cpu["scores"], **{k:cpu[k] for k in metadata})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original","new","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    value = compare(args.original,args.new)
    with args.output.open("x") as f:
        json.dump(value,f,indent=2)
        f.write("\n")
