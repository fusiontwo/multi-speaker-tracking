"""Dense, independently implemented time-constrained speaker-permutation WER."""
import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
BOUND=HERE.parents[1]/"dicow-direct-reaudit-20261203/runs/651c6876a2f045e99dd02c224ff6dbbd"
KEYS=("errors","length","insertions","deletions","substitutions")


def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()


def streams(segments,hyp,vocab):
    speakers={}
    for s in sorted(segments,key=lambda s:s["start_time"]):
        stream=speakers.setdefault(s["speaker"],[])
        words=s["words"].split()
        if not words:
            continue
        start,end=Decimal(s["start_time"]),Decimal(s["end_time"])
        unit=(end-start)/sum(map(len,words))
        index=0
        for w in words:
            lo=start+index*unit
            index+=len(w)
            hi=start+index*unit
            if hyp:
                center=(lo+hi)/2
                lo,hi=center-5,center+5
            stream.append((vocab.setdefault(w,len(vocab)),float(lo),float(hi)))
    return speakers


@njit
def pair(ref,hyp):
    n,m=len(ref),len(hyp)
    path=np.zeros((n+1,m+1),np.uint8)
    prev=np.arange(m+1,dtype=np.int32)
    cur=np.empty_like(prev)
    # Codes distinguish insertion, deletion and the two diagonal operations.
    path[0,1:]=1
    path[1:,0]=2
    for i in range(n):
        cur[0]=i+1
        for j in range(m):
            cost=cur[j]+1
            move=1
            if prev[j+1]+1<cost:
                cost=prev[j+1]+1
                move=2
            if ref[i,1]<hyp[j,2] and ref[i,2]>hyp[j,1]:
                different=int(ref[i,0]!=hyp[j,0])
                if prev[j]+different<cost:
                    cost=prev[j]+different
                    move=3+different
            cur[j+1]=cost
            path[i+1,j+1]=move
        prev,cur=cur,prev
    counts=np.zeros(5,np.int64)
    counts[0]=prev[m]
    counts[1]=n
    while n or m:
        move=path[n,m]
        if move==1:
            counts[2]+=1
            m-=1
        elif move==2:
            counts[3]+=1
            n-=1
        else:
            counts[4]+=int(move==4)
            m-=1
            n-=1
    return counts


def compute(ref,hyp):
    vocab={}
    a=streams(ref,False,vocab)
    b=streams(hyp,True,vocab)
    size=max(len(a),len(b))
    aa=list(a)+[None]*(size-len(a))
    bb=list(b)+[None]*(size-len(b))
    table=np.zeros((size,size,5),dtype=np.int64)
    for i,key in enumerate(aa):
        values=np.array(a.get(key,[]),dtype="f8").reshape(-1,3)
        for j,other in enumerate(bb):
            table[i,j]=pair(values,np.array(b.get(other,[]),dtype="f8").reshape(-1,3))
    ix,jx=linear_sum_assignment(table[:,:,0])
    counts=dict(zip(KEYS,table[ix,jx].sum(axis=0).tolist()))
    assert sum(counts[k] for k in KEYS[2:])==counts["errors"]
    return counts,[[aa[i],bb[j]] for i,j in zip(ix,jx)]


def roster(items):
    if len(set(items))!=len(items):
        raise ValueError("duplicate recording")
    return set(items)


def control():
    def seg(s,w,a,b):return dict(speaker=s,words=w,start_time=a,end_time=b)
    r=[seg("r1","one",0,1),seg("r2","two",5,6)]
    h=[seg("B","two",5,6),seg("A","one",0,1)]
    assert compute(r,h)[0]["errors"]==0
    assert compute(r,h[:1])[0]["deletions"]==1
    assert compute(r[:1],[seg("new","one",6,6)])[0]["errors"]==2
    assert compute(r[:1],[seg("new","one",Decimal("5.999"),Decimal("5.999"))])[0]["errors"]==0
    try:
        roster(["s","s"])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate control")
    assert roster(["s"])!=roster(["s","t"])


def run(receipt):
    raw=receipt.read_bytes()
    r=json.loads(raw)
    roots=Path(r["table"]).parent/"wer"
    files=sorted(p.name for p in roots.iterdir() if p.is_dir())
    expected=3000 if r["split"]=="libri3-both" else 160
    assert len(files)==r["sessions"]==expected and roster(files)==set(r["per_session"])
    rows={}
    totals=dict.fromkeys(KEYS,0)
    errors=[]
    for sid in files:
        bound=r["per_session"][sid]
        segments=[]
        for key,file in [("ref","ref.json"),("hyp","tcp_wer_hyp.json")]:
            data=(roots/sid/file).read_bytes()
            assert hash_bytes(data)==bound[key+"_sha256"]
            seg=json.loads(data,parse_float=Decimal)
            assert all(s["session_id"]==sid for s in seg)
            segments.append(seg)
        counts,assignment=compute(*segments)
        if any(counts[k]!=bound[k] for k in KEYS):
            errors.append(dict(id=sid,expected={k:bound[k] for k in KEYS},actual=counts))
        rows[sid]=dict(**counts,speaker_assignment=assignment)
        for k in KEYS:
            totals[k]+=counts[k]
    result=dict(receipt_sha256=hash_bytes(raw),source_sha256=hash_bytes(Path(__file__).read_bytes()),
                registration_sha256=hash_bytes((HERE/"registration.md").read_bytes()),
                sessions=expected,counts=totals,tcpwer=100*totals["errors"]/totals["length"],
                per_session=rows,disagreements=errors,verified=not errors and totals==r["counts"])
    file=HERE/(receipt.stem+".json")
    tmp=file.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,ensure_ascii=False,separators=(",",":"))+"\n")
    tmp.replace(file)
    print(receipt.stem,totals,len(errors),flush=True)
    return result["verified"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("receipt",nargs="*")
    args=p.parse_args()
    control()
    ok=True
    for name in args.receipt:
        ok=run(BOUND/(name+".json")) and ok
    raise SystemExit(0 if ok else 1)
