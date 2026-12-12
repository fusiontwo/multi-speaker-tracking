"""Standalone post-inference check, using only Python's standard library."""
import argparse
import csv
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
def records(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))

def score(truth,predictions):
    key=lambda r:tuple(r[k] for k in ("meeting_id","utterance_id","start_time","end_time","duration"))
    labels={key(r):r["speaker"] for r in truth}
    keys=[key(r) for r in predictions]
    if len(labels)!=len(truth) or len(keys)!=len(set(keys)) or set(keys)!=set(labels):
        raise ValueError("Mismatched sample IDs, oracle timing or duplicates")
    wrong=sum(r["inference_status"]!="ok" or r["predicted_speaker"]!=labels[key(r)] for r in predictions)
    return {"evaluated":len(truth),"errors":wrong,"sae_pct":wrong*100/len(truth)}

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--truth",type=Path,default=BASE.parent/"manifests/evaluation.csv")
    args.add_argument("--predictions",type=Path,default=BASE/"results/predictions.csv")
    opts=args.parse_args()
    print(json.dumps(score(records(opts.truth),records(opts.predictions)),indent=2))
