"""Validate speaker stream IDs against conditions and find changed natural batch partners."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[1]
BOUND = AUDIT/"dicow-direct-reaudit-20261203/runs/651c6876a2f045e99dd02c224ff6dbbd"
OUT = HERE/"speakers"

def load(path):
    return json.loads(path.read_bytes())

def manifest(command,key):
    raw, = [s for s in command if s.startswith(key+"=[")]
    with gzip.open(raw[len(key)+2:-1],"rt") as f:
        return list(map(json.loads,f))

def run(path):
    receipt = load(path)
    reference = manifest(receipt["command"],"data.eval_cutsets")
    masks = manifest(receipt["command"],"data.eval_diar_cutsets") if receipt["stage"]=="diar" else reference
    assert [m["id"] for m in masks]==[r["id"] for r in reference]
    root=Path(receipt["table"]).parent/"wer"
    sessions=receipt["per_session"]
    by_cut={row["cut_id"]:sid for sid,row in sessions.items()}
    assert len(by_cut)==len(sessions)==len(masks)
    items=[]
    quiet={}
    foreign={}
    for cut in masks:
        sid=by_cut[cut["id"]]
        parts=[t["cut"] for t in cut["tracks"]] if cut["type"]=="MixedCut" else [cut]
        wanted={str(s["speaker"]) for part in parts for s in part["supervisions"]}
        assert wanted
        items.extend((cut["id"],s) for s in sorted(wanted))
        raw=(root/sid/"tcp_wer_hyp.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sessions[sid]["hyp_sha256"]
        segs=json.loads(raw)
        assert all(s["session_id"]==sid for s in segs)
        got={str(s["speaker"]) for s in segs}
        if wanted-got:
            quiet[sid]=sorted(wanted-got)
        if got-wanted:
            foreign[sid]=sorted(got-wanted)
    natural=[items[i:i+2] for i in range(0,len(items),2)]
    padded=[items[i%len(items)] for i in range(((len(items)+15)//16)*16)]
    packed=[padded[i:i+2] for i in range(0,len(padded),2)]
    changed=[dict(index=i,natural=a,padded=b) for i,(a,b) in enumerate(zip(natural,packed)) if a!=b]
    answer=dict(sessions=len(by_cut),items=len(items),silent_or_unemitted=quiet,foreign=foreign,
                changed_companions=changed,padding_duplicates=len(padded)-len(items),
                receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    OUT.mkdir(exist_ok=True)
    tmp=OUT/(path.stem+".tmp")
    tmp.write_text(json.dumps(answer,indent=1)+"\n")
    tmp.replace(OUT/path.name)
    if foreign:
        raise ValueError(f"Foreign speaker IDs in {path.stem}")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--follow",action="store_true")
    args=parser.parse_args()
    todo={f"{split}-{mode}-{side}" for split in ("nsf","libri3-both") for mode in ("oracle","diar") for side in ("a","b")}
    while todo:
        for key in sorted(todo):
            p=BOUND/(key+".json")
            if p.is_file():
                run(p)
                todo.remove(key)
        if not args.follow or not todo:
            return
        reports=sorted(BOUND.glob("report-*.json"))
        if reports and load(reports[-1]).get("final"):
            raise RuntimeError(f"Final audit lacks {todo}")
        time.sleep(45)
if __name__=="__main__":
    main()
