"""Strict paired evaluation and cluster bootstrap. All output tables use percent units."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from validate import validate
from linguistic_proxy.check import load_membership
from build import ROOT, M, KEY

MODELS={"L":"llm-only","S":"spatial-only","V":"acoustic-only"}
GROUPS={"All":"all","Linguistic Ambiguity (proxy)":"linguistic_ambiguity_proxy","Spatial Ambiguity":"spatial_ambiguity","Short Utterances":"short_utterances"}
OUT=ROOT/"evaluation/results"
IDS=KEY[:2]

def merged(*, write_joined=True):
    validate()
    frame=pd.read_csv(M/"evaluation.csv")
    subs=pd.read_csv(M/"subsets.csv")
    subs=subs.merge(load_membership(M/"blind_review.csv"),on=IDS,validate="one_to_one")
    assert len(subs)==len(frame)
    df=frame.merge(subs,on=IDS,validate="one_to_one")
    assert len(df)==len(frame)
    for m,folder in MODELS.items():
        base=ROOT/folder
        path=base/"results/predictions.csv"
        receipt=json.loads((base/"results/receipt.json").read_text())
        assert receipt["mode"]=="full" and receipt["predictions_sha256"]==hashlib.sha256(path.read_bytes()).hexdigest()
        assert set(receipt["inputs"])=={"enrollment.csv","evaluation.csv"}
        assert all(hashlib.sha256((M/m/k).read_bytes()).hexdigest()==v for k,v in receipt["inputs"].items())
        assert all(hashlib.sha256((base/"src"/k).read_bytes()).hexdigest()==v for k,v in receipt["code"].items())
        assert hashlib.sha256((base/"configs/model.json").read_bytes()).hexdigest()==receipt["config_sha256"]
        assert receipt["total"]==len(frame)
        pred=pd.read_csv(path,keep_default_na=False)
        assert list(pred)==KEY+["predicted_speaker","inference_status","inference_time"]
        assert len(pred)==len(df) and np.isfinite(pred.inference_time).all() and (pred.inference_time>=0).all()
        p=pred.rename(columns={s:f"{m}_{s}" for s in pred if s not in KEY})
        df=df.merge(p,on=KEY,validate="one_to_one")
        assert len(df)==len(frame),f"Mismatched timing or missing {m} sample"
        df[m]=(df[f"{m}_inference_status"]!="ok")|(df[f"{m}_predicted_speaker"]!=df.speaker)
    if write_joined:
        df.to_csv(OUT/"joined.csv",index=False)
    return df

def bounds(values):
    good=values[np.isfinite(values)]
    return np.percentile(good,[2.5,97.5]).tolist() if len(good) else [np.nan,np.nan]

def stats(df,output=None,models=MODELS,*,contrast_models=None):
    output=OUT if output is None else output
    contrast_order = list(models if contrast_models is None else contrast_models)
    contrast_pairs = [sorted(pair, key=contrast_order.index) for pair in itertools.combinations(models, 2)]
    rng=np.random.default_rng(20261203)
    mids=sorted(df.meeting_id.unique())
    draws=rng.multinomial(len(mids),np.ones(len(mids))/len(mids),10000)
    summary,contrast,bootstrap=[],[],{}
    for group,col in GROUPS.items():
        sub=df[df[col]==1]
        counts=sub.groupby("meeting_id").size().reindex(mids,fill_value=0)
        denom=draws@counts.to_numpy()
        for m in models:
            errors=sub.groupby("meeting_id")[m].sum().reindex(mids,fill_value=0)
            bs=np.divide(100*(draws@errors.to_numpy()),denom,out=np.full(len(denom),np.nan),where=denom>0)
            rate=100*sub[m].mean()
            bootstrap[group,m]=bs
            delta=rate-summary[list(models).index(m)]["sae"] if group!="All" else 0
            lo,hi=bounds(bs); dl,dh=bounds(bs-bootstrap["All",m])
            assessed=int(df[col].notna().sum())
            summary.append(dict(group=group,model=m,n=len(sub) if assessed else np.nan,
                n_assessed=assessed,meetings=sub.meeting_id.nunique() if assessed else np.nan,
                errors=int(sub[m].sum()) if len(sub) else np.nan,sae=rate,low=lo,high=hi,
                delta_pp=delta,delta_low=dl,delta_high=dh,bootstrap_valid=np.isfinite(bs).sum()))
        for a,b in contrast_pairs:
            diff=bootstrap[group,a]-bootstrap["All",a]-bootstrap[group,b]+bootstrap["All",b]
            lo,hi=bounds(diff)
            contrast.append(dict(group=group,comparison=f"{a} minus {b}",delta_difference_pp=
                100*(sub[a].mean()-df[a].mean()-sub[b].mean()+df[b].mean()),low=lo,high=hi))
    pd.DataFrame(summary).to_csv(output/"metrics.csv",index=False)
    pd.DataFrame(contrast).to_csv(output/"contrasts.csv",index=False)

def error_overlap_tables(df,output,models=MODELS):
    pairs=[]
    for a,b in itertools.combinations(models,2):
        both=(df[a]&df[b]).sum(); union=(df[a]|df[b]).sum()
        extra={"first_model":a,"second_model":b} if len(models)>3 else {}
        pairs.append(dict(pair=a+b,intersection=both,union=union,jaccard_pct=100*both/union if union else np.nan,
                          joint_error_pct=100*both/len(df),**extra))
    pd.DataFrame(pairs).to_csv(output/"error_overlap.csv",index=False)
    df.groupby(list(models)).size().rename("n").to_csv(output/"error_patterns.csv")

def diagnostics(df,output=None,raw_directories=None):
    output=OUT if output is None else output
    raw_directories=raw_directories or {m:ROOT/folder/"results" for m,folder in MODELS.items()}
    models=list(raw_directories)
    df=df.copy()
    error_overlap_tables(df,output,models)
    df.groupby(["spatial_ambiguity","short_utterances"]).agg(n=("speaker","size"),
        meetings=("meeting_id","nunique"),median_duration=("duration","median"),mean_speakers=("num_speakers","mean"),
        **{m:(m,"mean") for m in models}).rename(columns={m:m+"_error_fraction" for m in models}).to_csv(output/"subset_overlap.csv")
    df.groupby("split").agg(n=("speaker","size"),meetings=("meeting_id","nunique"),
        **{m:(m,lambda x:100*x.mean()) for m in models}).to_csv(output/"by_split.csv")
    df["length_bin"]=pd.cut(df.duration,[-np.inf,.75,2,np.inf])
    adj=[]
    for condition,strata in [("spatial_ambiguity",["length_bin"]),("short_utterances",["spatial_ambiguity"]),
                             ("linguistic_ambiguity_proxy",["length_bin","spatial_ambiguity"])]:
        values=[]; weights=[]; strata_meetings=[]
        for group_key,g in df.groupby(["meeting_id",*strata],observed=True):
            mid=group_key[0]
            inside=g[g[condition]==1]; outside=g[g[condition]==0]
            if len(inside) and len(outside):
                values.append(100*(inside[models].mean()-outside[models].mean()))
                weights.append(len(g))
                strata_meetings.append(mid)
        effect=np.average(values,axis=0,weights=weights) if weights else [np.nan]*len(models)
        row=dict(condition=condition,matched_strata=len(weights),common_meetings=len(set(strata_meetings)),
                 n_common_support=sum(weights),**dict(zip(models,effect)))
        if weights:
            mids=sorted(df.meeting_id.unique())
            draws=np.random.default_rng(20261203).multinomial(len(mids),np.ones(len(mids))/len(mids),10000)
            w=draws[:,[mids.index(mid) for mid in strata_meetings]]*np.asarray(weights)
            denom=w.sum(axis=1)
            bs=(w[denom>0]@np.asarray(values))/denom[denom>0,None]
            for i,m in enumerate(models):
                row[m+"_low"],row[m+"_high"]=bounds(bs[:,i])
        adj.append(row)
    pd.DataFrame(adj).to_csv(output/"within_meeting.csv",index=False)
    s=pd.read_json(ROOT/"spatial-only/results/details.jsonl",lines=True)
    centers=json.loads((ROOT/"spatial-only/results/enrollment.json").read_text())
    assert centers==json.loads((ROOT/"spatial-only/results/enroll/enrollment.json").read_text())
    joined=df.merge(s,on=IDS,validate="one_to_one"); variation=[]
    for (mid,speaker),g in joined.groupby(["meeting_id","speaker"]):
        angle=g["doa_deg"].dropna().to_numpy()
        if not len(angle):continue
        v=np.exp(1j*np.deg2rad(angle)).mean()
        c=centers[mid][speaker]
        distances=abs((angle-c["representative_deg"]+180)%360-180)
        variation.append(dict(meeting_id=mid,speaker=speaker,n=len(g),valid_doa=len(angle),
            enrollment_mean=c["representative_deg"],enrollment_resultant=c["resultant_length"],
            evaluation_mean=np.rad2deg(np.angle(v))%360,evaluation_resultant=abs(v),
            median_drift_deg=np.median(distances),p90_drift_deg=np.percentile(distances,90)))
    pd.DataFrame(variation).to_csv(output/"doa_variation.csv",index=False)
    examples=[]
    selections=[(m,"all") for m in models]+[("S","spatial_ambiguity"),("V","short_utterances")]
    for m,condition in selections:
        eligible=df[df[condition]==1]
        own=eligible[eligible[m] & (eligible[models].sum(axis=1)==1)]
        if own.empty:own=eligible[eligible[m]]
        if own.empty:continue
        r=own.iloc[0]
        raw=map(json.loads,(raw_directories[m]/"details.jsonl").read_text().splitlines())
        detail=next(item for item in raw if (item["meeting_id"],item["utterance_id"])==(r.meeting_id,r.utterance_id))
        detail.pop("embedding",None)
        examples.append(dict(model=m,condition=condition,meeting_id=r.meeting_id,utterance_id=r.utterance_id,text=r.text,
             duration=r.duration,truth=r.speaker,predictions={k:r[k+"_predicted_speaker"] for k in models},
             diagnostic=detail))
    (output/"cases.json").write_text(json.dumps(examples,indent=2,ensure_ascii=False)+"\n")

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    df=merged(); stats(df); diagnostics(df)
    print("Scored complete validated cohort:",len(df))
