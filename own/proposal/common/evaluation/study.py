"""Read-only input paths and strict key alignment for the controlled study."""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parents[2]
RID=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
RUN=ROOT/'runs'/RID
REPORT=ROOT/'reports/overnight'/RID
FIG=ROOT/'figures/overnight'/RID
SEED=20261203
KEY=['meeting_id','utterance_id']
TIMES=['start_time','end_time','duration']
MODELS=['Qwen','Astra','Spatial','Acoustic']
SOURCES=dict(Qwen=ROOT/'llm-only/comparison-30b/results/30b',Astra=ROOT/'llm-only/frontier/results',Spatial=ROOT/'spatial-only/results',Acoustic=ROOT/'acoustic-only/results',Qwen4B=ROOT/'llm-only/results')
def out(i):
    return next((ROOT/'experiments').glob(f'E{i:02d}_*'))/'results'/RID

def csv(frame,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial')
    frame.to_csv(tmp,index=False); tmp.replace(path)

def dump(value,path):
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))+'\n')
    tmp.replace(path)

def keyhash(*parts):
    return hashlib.sha256(json.dumps(parts,ensure_ascii=False).encode()).hexdigest()

def read_details(model):
    return pd.read_json(SOURCES[model]/'details.jsonl',lines=True,convert_dates=False).set_index(KEY,verify_integrity=True)

def aligned():
    truth=pd.read_csv(ROOT/'manifests/evaluation.csv').set_index(KEY,verify_integrity=True)
    for m,base in SOURCES.items():
        pred=pd.read_csv(base/'predictions.csv',keep_default_na=False).set_index(KEY,verify_integrity=True)
        assert set(truth.index)==set(pred.index),m
        pred=pred.reindex(truth.index)
        np.testing.assert_allclose(truth[TIMES],pred[TIMES],rtol=0,atol=1e-8)
        truth[m]=pred.predicted_speaker
        truth[m+'_ok']=pred.inference_status.eq('ok')
        truth[m+'_err']=~truth[m+'_ok'] | truth[m].ne(truth.speaker)
        truth[m+'_time']=pred.inference_time
    for path in [ROOT/'manifests/subsets.csv',ROOT/'evaluation/linguistic_proxy/membership.csv']:
        df=pd.read_csv(path).set_index(KEY,verify_integrity=True)
        assert set(truth.index)==set(df.index)
        truth=truth.join(df)
    return truth.reset_index()

def assignment(g,model):
    d=g[g[model+'_ok']]
    if d.empty: return {}
    matrix=d.pivot_table(index=model,columns='speaker',values='duration',aggfunc='sum',fill_value=0)
    a,b=linear_sum_assignment(-matrix.to_numpy())
    return dict(zip(matrix.index[a],matrix.columns[b]))

def mapped(g,model):
    return g[model].map(assignment(g,model)).eq(g.speaker) & g[model+'_ok']

def draws(meetings,n=10000):
    k=len(meetings)
    return np.random.default_rng(SEED).multinomial(k,np.full(k,1/k),n)

def ratio(numer,denom,weights):
    a=weights@np.asarray(numer,dtype=float); b=weights@np.asarray(denom,dtype=float)
    return np.divide(100*a,b,out=np.full(len(b),np.nan),where=b>0)

def bounds(x):
    x=np.asarray(x); x=x[np.isfinite(x)]
    return np.quantile(x,[.025,.975]) if len(x) else [np.nan,np.nan]

def cluster(frame,numer,denom):
    mat=pd.DataFrame({'a':np.asarray(numer),'b':np.asarray(denom),'m':frame.meeting_id.to_numpy()}).groupby('m').sum()
    res=ratio(mat.a,mat.b,draws(mat.index))
    return (100*mat.a.sum()/mat.b.sum() if mat.b.sum() else np.nan,*bounds(res))

def rank_metrics(y,score):
    from scipy.stats import rankdata
    y=np.asarray(y,dtype=bool); score=np.asarray(score,float)
    if len(set(y))<2: return np.nan,np.nan
    pos=y.sum(); ranks=rankdata(score)
    auc=(ranks[y].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos))
    idx=np.argsort(-score,kind='stable'); last=np.r_[np.diff(score[idx])!=0,True]
    tp=np.cumsum(y[idx])[last]; predicted=np.arange(1,len(y)+1)[last]
    ap=np.sum(np.diff(np.r_[0,tp])/pos*tp/predicted)
    return auc,ap
