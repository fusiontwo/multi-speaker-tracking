"""Freeze subgroup membership before any evaluation prediction is examined."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from build import M, ROOT, write_csv

def read(p):
    with p.open(newline="") as f: return list(csv.DictReader(f))

def key(r):
    return r["meeting_id"],r["utterance_id"]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reviews", type=Path)
    args=parser.parse_args()
    rows=read(M/"evaluation.csv")
    stats=json.loads((ROOT/"spatial-only/results/enroll/enrollment.json").read_text())
    review={}
    if args.reviews:
        filled=read(args.reviews)
        if len(rows)!=len(filled) or {key(r) for r in filled}!={key(r) for r in rows}:
            raise ValueError("Review packet must cover the entire cohort")
        for r in filled:
            ids={x.strip() for x in r["plausible_ids"].split(",")}
            if not r["reviewer"].strip() or not ids<=stats[r["meeting_id"]].keys():
                raise ValueError(f"Invalid blind judgment for {key(r)}")
            review[key(r)]=int(len(ids)>=2)
    flags=[]
    for r in rows:
        mid,s= r["meeting_id"],r["speaker"]
        centers={k:v["representative_deg"] for k,v in stats[mid].items()}
        gap=min(abs((centers[s]-v+180)%360-180) for k,v in centers.items() if k!=s)
        flags.append(dict(meeting_id=mid,utterance_id=r["utterance_id"],all=1,
             linguistic_ambiguity=review.get(key(r),""),spatial_ambiguity=int(gap<=15),
             short_utterances=int(float(r["duration"])<=0.75),nearest_enrollment_gap_deg=gap))
    write_csv(M/"subsets.csv",flags)
    files=sorted(M.rglob("*.csv"))
    out="".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(M)}\n" for p in files)
    lock=M/"frozen.sha256"
    if lock.exists() and lock.read_text()!=out: raise ValueError("Manifest lock differs")
    if not lock.exists(): lock.write_text(out)
    print(f"Locked {len(flags)} subset rows, {len(review)} independent reviews")
if __name__=="__main__":main()
