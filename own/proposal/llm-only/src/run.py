"""One model process. Only projected, explicitly allowlisted files are opened."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import model

BASE=Path(__file__).resolve().parents[1]
KEY=["meeting_id","utterance_id","start_time","end_time","duration"]
SCHEMA=KEY+["predicted_speaker","inference_status","inference_time"]

def load(path,extra):
    with path.open(newline="") as f:
        reader=csv.DictReader(f)
        if set(reader.fieldnames)!=set(KEY)|extra:
            raise ValueError(f"Unexpected columns in {path}")
        rows=list(reader)
    keys={(r["meeting_id"],r["utterance_id"]) for r in rows}
    if len(keys)!=len(rows) or not keys: raise ValueError(f"Invalid IDs: {path}")
    return rows

def dump(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    args=argparse.ArgumentParser()
    args.add_argument("--manifests",type=Path,default=BASE.parent/"manifests"/model.MODALITY)
    args.add_argument("--data",type=Path,default=BASE.parent/"data")
    args.add_argument("--out",type=Path,default=BASE/"results")
    args.add_argument("--mode",choices=["enroll","smoke","full"],default="full")
    opt=args.parse_args()
    cfgpath=BASE/"configs/model.json"
    cfg=json.loads(cfgpath.read_text())
    out=opt.out if opt.mode=="full" else opt.out/opt.mode
    out.mkdir(exist_ok=True,parents=True)
    enpath=opt.manifests/"enrollment.csv"
    evpath=opt.manifests/"evaluation.csv"
    en=load(enpath,model.INPUTS|{"speaker"})
    groups=defaultdict(list)
    for r in en: groups[r["meeting_id"]].append(r)
    rows=[] if opt.mode=="enroll" else load(evpath,model.INPUTS|getattr(model,"EVAL_EXTRA",set()))
    if opt.mode=="smoke": rows=rows[:2]
    meetings=list(dict.fromkeys(r["meeting_id"] for r in rows)) if rows else list(groups)
    assert all(set(Counter(r["speaker"] for r in groups[m]).values())=={3} for m in meetings)
    net=model.Model(cfg,BASE,opt.data)
    profiles,stats,problems={},{},{}
    for mid in meetings:
        try: profiles[mid],stats[mid]=net.enroll(groups[mid])
        except Exception:
            problems[mid]=traceback.format_exc()
            print(mid,problems[mid],file=sys.stderr,flush=True)
    dump(out/"enrollment.json",stats)
    dump(out/"problems.json",problems)
    receipt=dict(mode=opt.mode,config=cfg,python=sys.version,platform=platform.platform(),
              interpreter=sys.executable,inputs={enpath.name:digest(enpath)},code={
              p.name:digest(p) for p in sorted((BASE/"src").iterdir()) if p.suffix in (".py",".cc")},
              config_sha256=digest(cfgpath),meetings=len(meetings))
    if opt.mode=="enroll":
        dump(out/"receipt.json",receipt)
        if problems: raise RuntimeError("Enrollment errors; see problems.json")
        return
    receipt["inputs"][evpath.name]=digest(evpath)
    counts=Counter()
    with (out/"predictions.csv.partial").open("w",newline="") as f, (out/"details.jsonl.partial").open("w") as d:
        writer=csv.DictWriter(f,fieldnames=SCHEMA)
        writer.writeheader()
        for offset in range(0,len(rows),cfg["batch_size"]):
            batch=rows[offset:offset+cfg["batch_size"]]
            start=time.perf_counter()
            fields=model.INPUTS|model.EVAL_EXTRA
            try:
                args=[({k:r[k] for k in fields},profiles[r["meeting_id"]]) for r in batch]
                predictions=net.predict_batch(args)
                assert len(predictions)==len(batch)
            except Exception:
                print(traceback.format_exc(),file=sys.stderr,flush=True)
                predictions=[]
                for r in batch:
                    try: result=net.predict({k:r[k] for k in fields},profiles[r["meeting_id"]])
                    except Exception:
                        result=("","inference_error",{"error":traceback.format_exc()})
                    predictions.append(result)
            elapsed=time.perf_counter()-start
            for r,(pred,status,detail) in zip(batch,predictions):
                writer.writerow({k:r[k] for k in KEY}|dict(predicted_speaker=pred,inference_status=status,
                                inference_time=f"{elapsed/len(batch):.6f}"))
                d.write(json.dumps({"meeting_id":r["meeting_id"],"utterance_id":r["utterance_id"],
                        "batch_size":len(batch),"batch_seconds":elapsed}|detail,ensure_ascii=False)+"\n")
                counts[status]+=1
            f.flush();d.flush();print(f"{offset+len(batch)}/{len(rows)}",flush=True)
    for name in ["predictions.csv","details.jsonl"]: (out/(name+".partial")).replace(out/name)
    receipt.update(counts=counts,predictions_sha256=digest(out/"predictions.csv"),total=len(rows))
    dump(out/"receipt.json",receipt)

if __name__=="__main__":main()
