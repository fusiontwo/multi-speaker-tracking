"""OBS4 matched, frozen probes. Split selection only on synthetic development shards."""
import argparse
import json
from pathlib import Path

import numpy as np

RAW = Path("results/raw")
GRID = np.arange(36)*10
FEATURES = [f"{pool}{i}" for pool in ("mean","cls") for i in range(5)] + ["emb","az"]


def delta(a,b):
    return np.abs((a-b+180)%360-180)


def average_precision(y,score):
    order=np.argsort(-score,kind="stable")
    hits=y[order].astype(float)
    if hits.sum()==0:
        return None
    s=score[order]
    ends=np.r_[s[:-1]!=s[1:],True]
    c=hits.cumsum()[ends]
    return float(np.dot(c/(1+np.flatnonzero(ends)),np.diff(np.r_[0,c]))/hits.sum())


def gather(split,n,acoustic):
    def load(prefix,keys):
        rows=[]
        for i in range(n):
            with np.load(RAW/f"{prefix}_{split}_{i:04}.npz") as d:
                rows.append([d[k] for k in keys])
        return [np.concatenate(items) for items in zip(*rows)]

    y,power,az = load("audio",["y","power","az"])
    act = y.reshape(-1,24,2)
    active = act.sum(1)>=6
    overlap = (act.all(-1).sum(1)>=6)
    energy = (power.reshape(-1,24,2)*act.all(-1)[...,None]).sum(1)
    gap = 10*np.log10((energy.max(1)+1e-15)/(energy.min(1)+1e-15))
    weak = overlap & (gap>=6)
    angles = np.repeat(az,24,axis=0)
    widx = energy.argmin(-1)
    weakaz = angles[np.arange(len(energy)),widx]
    count = active.any(1).astype(int) + overlap
    # Count core labels refer to concurrent speech, not the number of distinct turns.
    targets = np.column_stack([np.eye(3)[count],overlap,weak])
    if acoustic:
        p,h=load("ac",["p","h"])
        undercount = ((act.sum(-1)>(p.reshape(-1,24,8)>=.5).sum(-1)).sum(1)>=6)
        targets = np.column_stack([targets,undercount])
    map_all = (np.exp(-.5*(delta(angles[:,:,None],GRID)/10)**2)*active[...,None]).max(1)
    map_weak = np.exp(-.5*(delta(weakaz[:,None],GRID)/10)**2)*weak[:,None]
    targets = np.column_stack([targets,map_all,map_weak])
    cls,mean,emb,az = load("pc",["cls","mean","emb","az"])
    pool = {f"{k}{i}":z[:,:,i] for k,z in [("cls",cls),("mean",mean)] for i in range(5)}
    pool.update(az=az,emb=emb)
    if acoustic:
        pool.update(nemo_p=p.reshape(-1,24,24,8).mean(2),nemo_h=h)
    return dict(features=pool,target=targets,angles=angles,active=active,weakaz=weakaz,widx=widx)


def features(d,key):
    x=d["features"][key]
    x=x.reshape(-1,x.shape[-1]).astype(np.float64)
    return np.pad(x,[(0,0),(0,256-x.shape[-1])])


def score_maps(scores,d,threshold=None):
    # At most two angular hypotheses. Circular local maxima + >=20 degree separation.
    a=scores.argmax(1)
    mask=(scores>=np.roll(scores,1,axis=1)) & (scores>np.roll(scores,-1,axis=1))
    second=np.where((delta(GRID[a,None],GRID)>=20)&mask,scores,-np.inf)
    b=second.argmax(1)
    peak_scores=np.stack([scores.max(1),second.max(1)],1)
    pred=GRID[np.stack([a,b],1)]
    act=d["active"]
    dist=np.where(act[:,None],delta(pred[:,:,None],d["angles"][:,None]),1e6)
    nearest=dist[:,0].argmin(1)
    ok=dist<=15
    one=ok[:,0].any(1)
    both=(ok[:,0,0]&ok[:,1,1]) | (ok[:,0,1]&ok[:,1,0])
    second_only=(~one)&ok[:,1].any(1)
    hits=np.stack([one,both|second_only],1)
    if threshold is None:
        s=peak_scores.ravel()
        order=np.argsort(-s)
        valid=np.where(np.r_[s[order][:-1]!=s[order][1:],True] & np.isfinite(s[order]))[0]
        f1=2*hits.ravel()[order].cumsum()[valid]/(1+valid+act.sum())
        threshold=s[order[valid[f1.argmax()]]]
    keep=peak_scores>=threshold
    n=keep.sum()
    recall_both=both&keep[:,1]
    w=d["target"][:,4].astype(bool)
    nearest_second=dist[:,1].argmin(1)
    weak_ok=recall_both | ((d["widx"]==nearest)&one&keep[:,0]) | ((d["widx"]==nearest_second)&second_only&keep[:,1])
    return dict(threshold=float(threshold),predicted=int(n),true=int(act.sum()),
                f1_15=float(2*(hits&keep).sum()/(n+act.sum())),
                both15=float(recall_both[d["target"][:,3]>0].mean()),
                multipeak_weak15=float(weak_ok[w].mean()))


def evaluate(d,logits):
    y=d["target"]
    w=y[:,4]>0
    metrics=dict(overlap_ap=average_precision(y[:,3],logits[:,3]),
                 count_mae=float(np.abs(y[:,:3].argmax(-1)-logits[:,:3].argmax(-1)).mean()),
                 weak_ap=average_precision(w,logits[:,4]))
    if logits.shape[1]==78:
        metrics["undercount_ap"]=average_precision(y[:,5],logits[:,5])
    pred=GRID[logits[:,-36:].argmax(-1)]
    metrics["weakhead_acc15"]=float((delta(pred[w],d["weakaz"][w])<=15).mean())
    return metrics


def train_probe(train,dev,key):
    x=features(train,key)
    mu=x.mean(0)
    scale=np.maximum(x.std(0),1.e-5)
    x=(x-mu)/scale
    y=train["target"]
    bias=y.mean(0)
    # Same fixed regularization for every layer; closed-form fit. No test access.
    weights=np.linalg.solve(x.T@x+len(x)*.1*np.eye(256),x.T@(y-bias))
    query=(features(dev,key)-mu)/scale
    logits=query@weights+bias
    metrics=evaluate(dev,logits)
    metrics.update(score_maps(logits[:,-72:-36],dev))
    # ORACLE enrollment, query from subsequent windows. Identifies known active source
    # by closest prototype in the same scene. No train speaker classification.
    active=dev["active"].reshape(-1,24,2)
    enroll=active[:,:9] & (active[:,:9].sum(-1,keepdims=True)==1)
    query=query.reshape(-1,24,256)
    proto=enroll.transpose(0,2,1)@query[:,:9]
    def unit(a):
        return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-9)
    pred=unit(query[:,9:])@unit(proto).transpose(0,2,1)
    missing=(~enroll.any(1).all(-1))[:,None]
    sel=(active[:,9:].sum(-1)==1)&~missing
    acc=(pred.argmax(-1)==active[:,9:].argmax(-1))[sel]
    id_0=(sel&active[:,9:,0])
    id_1=(sel&active[:,9:,1])
    correct=pred.argmax(-1)==active[:,9:].argmax(-1)
    metrics.update(oracle_id_acc=float(acc.mean()),oracle_id_n=int(sel.sum()),
                   oracle_id_balanced_acc=float(.5*(correct[id_0].mean()+correct[id_1].mean())),
                   oracle_id_support=[int(id_0.sum()),int(id_1.sum())])
    return metrics,dict(weights=weights,mu=mu,scale=scale,bias=bias)


def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("--acoustic",action="store_true")
    pa.add_argument("--n",type=int,default=32)
    args=pa.parse_args()
    train=gather("train",args.n,args.acoustic)
    dev=gather("dev",8,args.acoustic)
    fields=FEATURES+(["nemo_p","nemo_h"] if args.acoustic else [])
    results={}
    state={}
    for k in fields:
        metrics,params=train_probe(train,dev,k)
        state.update({k+"_"+p:a for p,a in params.items()})
        results[k]=metrics
        print(k,metrics,flush=True)
    counts={split:dict(blocks=len(d["target"]),overlap=int(d["target"][:,3].sum()),weak=int(d["target"][:,4].sum()))
            for split,d in [("train",train),("dev",dev)]}
    if args.acoustic:
        for split,d in [("train",train),("dev",dev)]:
            counts[split]["undercount"]=int(d["target"][:,5].sum())
    best=max(FEATURES[:10],key=lambda k:results[k]["weak_ap"])
    print(counts,best)
    suffix="_ac" if args.acoustic else ""
    stem=RAW/f"phase_probe_{args.n}{suffix}"
    np.savez(stem.with_suffix(".npz"),**state)
    stem.with_suffix(".json").write_text(json.dumps(dict(counts=counts,best=best,dev=results),indent=2)+"\n")


if __name__=="__main__":
    main()
