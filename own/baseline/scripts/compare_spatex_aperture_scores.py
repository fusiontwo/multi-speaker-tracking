"""Compare all 1,000 native SPATEX scores across the two room generators."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

from common.file_hash import sha256_file
from scripts.score_spatex_extrapolation import cohort


def compare(original, corrected, audio):
    rows = defaultdict(list)
    receipts = {}
    for mics in (9,10):
        name = f"unmatched_{mics}mic"
        before, first = cohort(original, original, "unmatched", mics)
        after, second = cohort(corrected, corrected, "unmatched", mics)
        paired = json.loads((corrected/(name+"_paired.json")).read_text())
        if (set(before) != set(after) or paired["count"] != 500
                or paired["protocol"]["original_inputs"] != first["inputs_sha256"]
                or paired["corrected_inputs"] != second["inputs_sha256"]
                or any(first[key]!=second[key] for key in ("checkpoint_sha256","device","batch","seed"))):
            raise ValueError(f"Different inference or missing paired acoustic inputs in {name}")
        manifest = json.loads((corrected/(name+"_inputs.json")).read_text())
        receipts[name] = dict(before=first, after=second, geometry_sha256=sha256_file(corrected/(name+"_paired.json")))
        for key in sorted(before):
            metadata = audio/"seg_2s"/name/"meta"/(key+".json")
            if sha256_file(metadata) != manifest["inputs"][int(key)]["meta"]:
                raise ValueError(f"Changed evaluation geometry: {metadata}")
            geometry = json.loads(metadata.read_text())["geometry_type"]
            rows[geometry].append(dict(microphones=mics,scene=key,before=before[key],after=after[key]))
    if set(rows) != {"random","sparse"} or sum(map(len,rows.values()))!=1000:
        raise ValueError("Both regenerated unseen geometry populations are required")
    stats = {}
    for name, members in rows.items():
        differences = [r["after"]-r["before"] for r in members]
        stats[name] = dict(scenes=len(members),mean_change_db=fmean(differences),
                           max_absolute_change_db=max(map(abs,differences)),exact_scenes=differences.count(0.))
    all_rows = [r for members in rows.values() for r in members]
    return dict(samples=1000,metric="reference-microphone SI-SNR improvement (dB)",paper_db=15.98,
                before_db=fmean(r["before"] for r in all_rows),after_db=fmean(r["after"] for r in all_rows),
                groups=stats,receipts=receipts,scene_scores=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("original","corrected","corrected_audio","out"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    result=compare(a.original,a.corrected,a.corrected_audio)
    with a.out.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
