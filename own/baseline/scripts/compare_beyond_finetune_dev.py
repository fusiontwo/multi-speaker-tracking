"""Compare the same first 20 fine-tuning updates from two registered pretraining runs."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from evaluation.io import digest, read_jsonl


def read(path):
    return json.loads(path.read_text())


def summarize(folder, completion):
    checkpoint = folder / "epoch_001.pt"
    metadata = read(folder/"provenance.json")
    pretraining = read(completion)
    if metadata["initialization_sha256"] != pretraining["checkpoint_sha256"]:
        raise ValueError("Wrong upstream initialization")
    epoch = read_jsonl(folder/"training.jsonl")[0]
    rows = read(folder/"validation_001.json")
    roster = {r["session"] for r in rows}
    if (epoch["epoch"] != 1 or epoch["steps"] != 20 or len(rows)!=41 or len(roster)!=41
            or {"voxconverse:"+s for s in roster} != set(metadata["dev_groups"]) or len(metadata["train_groups"])!=155):
        raise ValueError("Different epoch, number of updates or validation recordings")
    seconds = {key:sum(r[key] for r in rows) for key in ("reference_speaker_seconds","miss_seconds","false_alarm_seconds","confusion_seconds")}
    der = sum(seconds[k] for k in ("miss_seconds","false_alarm_seconds","confusion_seconds"))/seconds["reference_speaker_seconds"]
    index = [r for r in read(folder/"validation_index.json") if Path(r["path"]).name == checkpoint.name]
    if not math.isclose(der,epoch["validation_der"],rel_tol=1e-12) or (index and index[0]["der"]!=epoch["validation_der"]):
        raise ValueError("Inconsistent pooled validation DER")
    result = dict(checkpoint_sha256=digest(checkpoint), initialization_sha256=metadata["initialization_sha256"],
                  pretraining_updates=pretraining["steps_completed"], simulated_scenes=pretraining["source_corpus_recordings"],
                  training_provenance_sha256=digest(folder/"provenance.json"), feature_manifest_sha256=digest(folder/"feature_evidence.json"),
                  dev_scores_sha256=digest(folder/"validation_001.json"), reference_seconds=seconds,
                  DER_percent=100*der, estimated_count_histogram=dict(Counter(r["estimated_count"] for r in rows)),
                  exact=sum(r["estimated_count"]==r["reference_count"] for r in rows),
                  within_one=sum(abs(r["estimated_count"]-r["reference_count"])<=1 for r in rows))
    return result, metadata, rows


def compare(folders, completions):
    data=[summarize(f,c) for f,c in zip(folders,completions,strict=True)]
    protocol=[{k:v for k,v in p.items() if k!="initialization_sha256"} for _,p,_ in data]
    if protocol[0]!=protocol[1]:
        raise ValueError("Different first-epoch fine-tuning protocols")
    features=[[{k:v for k,v in r.items() if k!="feature_seconds"} for r in read(d/"feature_evidence.json")] for d in folders]
    if features[0]!=features[1] or len(features[0])!=196:
        raise ValueError("Different frontend inputs, labels or order")
    return dict(training_recordings=155, development_recordings=41, common_updates=20,
                feature_and_label_hashes_equal=len(features[0]), runs=[x[0] for x in data],
                per_meeting={row["session"]:[r for _,_,rows in data for r in rows if r["session"]==row["session"]] for row in data[0][2]},
                scope="Development comparison after one epoch, serial batch normalization. Initializations differ in training duration and simulated corpus size.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--folders",type=Path,nargs=2,required=True)
    p.add_argument("--completions",type=Path,nargs=2,required=True)
    a=p.parse_args()
    result=compare(a.folders,a.completions)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(json.dumps(result["runs"]))
