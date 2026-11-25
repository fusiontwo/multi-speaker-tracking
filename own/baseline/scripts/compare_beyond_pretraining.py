"""Compare existence outputs from two pretraining budgets on the same recordings at the frozen thresholds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from common.file_hash import sha256_file
from scripts.archive_beyond_predictions import open_predictions


def load(directory):
    score = json.loads((directory/"score.json").read_text())
    digest = hashlib.sha256()
    rows = []
    with open_predictions(directory) as stream:
        for line in stream:
            digest.update(line)
            rows.append(json.loads(line))
    if digest.hexdigest() != score["predictions_sha256"]:
        raise ValueError("Changed predicted output")
    if len(rows) != len(score["sessions"]) or {r["session"] for r in rows} != set(score["sessions"]):
        raise ValueError("Incomplete evaluation")
    return score,{r["session"]:r for r in rows}


def compare(old, fresh):
    scores, outputs = zip(*(load(d) for d in (old,fresh)))
    if sha256_file(old/"inputs.jsonl")!=sha256_file(fresh/"inputs.jsonl") or set(outputs[0])!=set(outputs[1]) or len(outputs[0])!=129:
        raise ValueError("Different test inputs")
    meetings = {}
    ranges = [[],[]]
    for sid in sorted(outputs[0]):
        before,after=(out[sid] for out in outputs)
        if any(before[k]!=after[k] for k in ("recording","seed","recording_seed","decision_thresholds","model_config","feature_config")):
            raise ValueError("Different inference conditions")
        details=[]
        for i,r in enumerate((before,after)):
            p=np.array(r["existence_probabilities"])
            if len(p)!=9 or not np.isfinite(p).all() or r["decision_thresholds"]!={"existence":.5,"activity":.5}:
                raise ValueError("Different decision thresholds or slot count")
            stop=next((j for j,x in enumerate(p) if x<=.5),len(p))
            if stop!=r["estimated_count"] or stop!=scores[i]["sessions"][sid]["estimated"]:
                raise ValueError("Invalid first-stop count")
            ranges[i].append(p)
            details.append(dict(estimated=stop, later_positive=int(np.sum(p[stop+1:]>.5))))
        meetings[sid]=details
    runs=[]
    for probs,score in zip(ranges,scores):
        values=np.stack(probs)
        runs.append(dict(checkpoint_sha256=score["checkpoint_sha256"],predictions_sha256=score["predictions_sha256"],
                         slot_probability_minima=values.min(0).tolist(),slot_probability_maxima=values.max(0).tolist(),
                         first_stop=score["estimated_count_histogram"],DER_percent=100*score["DER"],
                         exact_percent=100*score["exact"],within_one_percent=100*score["within_one"]))
    return dict(runs=runs,meetings=meetings,count_changed=sum(a["estimated"]!=b["estimated"] for a,b in meetings.values()),
                recordings_with_later_positive=[sum(pair[i]["later_positive"]>0 for pair in meetings.values()) for i in (0,1)],
                scope="Same 129 NOTSOFAR transfer recordings, no threshold fitting. Local 128 and 1024 update checkpoints differ in both training budget and corpus. Native inference backends also differ.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("first","second","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    result=compare(a.first,a.second)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k!="meetings"}))
