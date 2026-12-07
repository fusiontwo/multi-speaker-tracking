"""Attribute frozen AMI raw/oracle DER to stable versus changing 100-ms SAD blocks."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

here=Path(__file__).resolve().parent
output=here.parents[1]/".artifacts/outputs/lseend-paperfaithful-20261202"

def sha(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1048576), b""):
            h.update(block)
        return h.hexdigest()

def components(ref, hyp, buckets):
    # Maximize total matched speaker time once per recording, as in DER.
    a,b=linear_sum_assignment(-(ref.T.astype(np.int64)@hyp.astype(np.int64)))
    correct=(ref[:,a]&hyp[:,b]).sum(axis=1)
    rr,hh=ref.sum(axis=1),hyp.sum(axis=1)
    counts={"total":rr, "missed detection":np.maximum(rr-hh,0), "false alarm":np.maximum(hh-rr,0),
            "confusion":np.minimum(rr,hh)-correct, "correct":correct}
    return {name:{k:int(v[mask].sum()) for k,v in counts.items()} for name,mask in buckets.items()}

def split(side,part):
    folder=output/side/f"run-{part}-S5"
    data=output/side/f"data-{part}"
    score=json.loads((folder/"score.json").read_text())
    utt=dict(l.split() for l in (data/"utt2spk").read_text().splitlines())
    segments=defaultdict(list)
    for line in (data/"segments").read_text().splitlines():
        uid,rec,start,end=line.split()
        segments[rec].append((utt[uid],int(np.rint(float(start)*8000/80)),int(np.rint(float(end)*8000/80))))
    rows={}
    for rec,parts in segments.items():
        raw=folder/"h5"/(rec+".h5")
        sad=folder/"oracle-sad"/(rec+".h5")
        with h5py.File(raw) as f: pred=f["T_hat"][:]
        with h5py.File(sad) as f: oracle=f["T_hat"][:].astype(bool)
        n=len(pred)*10
        ref=np.zeros((n,len({s for s,_,_ in parts})),bool)
        spks=sorted({s for s,_,_ in parts})
        for spk,start,end in parts:
            ref[start:end,spks.index(spk)]=True
        active=ref.any(axis=1)
        sampled=active[::10]
        native=(pred>.5)&sampled[:,None]
        restore=sampled&~native.any(axis=1)
        native[restore,pred[restore].argmax(axis=1)]=True
        assert np.array_equal(native,oracle)
        mixed=np.repeat(active.reshape(-1,10).any(1)!=active.reshape(-1,10).all(1),10)
        buckets={"all":np.ones(n,bool),"SAD_boundary":mixed,"stable_SAD":~mixed}
        row=dict(oracle_restore_frames=int(restore.sum()),posterior_sha256=sha(raw),oracle_sha256=sha(sad),
                 sad_label_sha256=hashlib.sha256(sampled.tobytes()).hexdigest(),
                 speech_disagreement_after_native_upsampling=int((active!=np.repeat(sampled,10)).sum()))
        for name,h in [("raw",pred>.5),("oracle_sad",oracle)]:
            c=components(ref,h.repeat(10,axis=0),buckets)
            prior=score[name]["per_recording"][rec]
            assert all(v==prior[k] for k,v in c["all"].items()),(side,part,rec,c["all"],prior)
            row[name]=c
        rows[rec]=row
    total={}
    for mode in ("raw","oracle_sad"):
        total[mode]={bucket:{k:sum(r[mode][bucket][k] for r in rows.values()) for k in next(iter(rows.values()))[mode][bucket]}
                     for bucket in ("all","SAD_boundary","stable_SAD")}
        all_counts=total[mode]["all"]
        total[mode]["der"]=100*(1-all_counts["correct"]/all_counts["total"]+all_counts["false alarm"]/all_counts["total"])
        assert abs(total[mode]["der"]-score[mode]["DER_percent"])<1e-9
    return dict(segments_sha256=sha(data/"segments"),totals=total,meetings=rows)

if __name__=="__main__":
    result={f"{s}-{p}":split(s,p) for s in ("A","B") for p in ("test","dev")}
    (here/"lseend-oracle.json").write_text(json.dumps(result,indent=1)+"\n")
