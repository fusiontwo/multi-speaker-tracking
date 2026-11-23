"""Fixed-gallery counterfactual: identical anonymous enrolments and candidate queries for every modality."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from common import OUT,cohort,digest,read,save
from inventory import load_features,observations,Memory,score
from scoring import refs,score_session

MODES=['acoustic','spatial','combined']


def blind_one(row):
    sid=row['session'];stage=row['split'];rules=read(OUT/'frozen_rules.json')
    d=pd.read_csv(OUT/'blind'/stage/(sid+'.csv.gz'))
    mono=d[d.policy=='mono_immediate'].set_index('block')
    gallery={};snapshot={};epoch=-1;f=[];snapshots=[]
    for o in observations(load_features(sid),rules['detector']):
        i=o.block//30
        if i!=epoch:
            epoch=i
            # Reconstruct immutable vectors. No profile update from the present 30-second evaluation panel.
            import copy
            snapshot={k:copy.copy(v) for k,v in gallery.items()}
            snapshots.append(dict(session=sid,panel=i,tracks=' '.join(map(str,snapshot))))
        if epoch and snapshot:
            keys=list(snapshot);ms=list(snapshot.values())
            rec=dict(session=sid,cohort=row['cohort'],panel=i,block=o.block,branch=o.branch,gallery_size=len(keys))
            for m in MODES:
                values=score(o.a,o.s,ms,m);ix=int(values.argmax())
                rec[m+'_track']=keys[ix];rec[m+'_score']=float(values[ix])
            f.append(rec)
        if o.branch==0:
            e=mono.loc[o.block]
            if e.action!='DEFER':
                k=int(e.track)
                if k not in gallery:gallery[k]=Memory(o)
                else:gallery[k].add(o)
    return f,snapshots


def blind(stage,workers):
    with ProcessPoolExecutor(workers) as pool:res=list(pool.map(blind_one,cohort(stage)))
    for k,name in [(0,'queries'),(1,'snapshots')]:
        p=OUT/(stage+'_shared_'+name+'.csv.gz')
        pd.DataFrame([v for pair in res for v in pair[k]]).to_csv(p,index=False,compression={'method':'gzip','mtime':0})
    save(OUT/(stage+'_shared_receipt.json'),{k:digest(OUT/(stage+'_shared_'+k+'.csv.gz')) for k in ['queries','snapshots']})


def labelled(stage):
    seal=read(OUT/(stage+'_shared_receipt.json'))
    path=OUT/(stage+'_shared_queries.csv.gz');assert digest(path)==seal['queries']
    sfile=OUT/(stage+'_shared_snapshots.csv.gz');assert digest(sfile)==seal['snapshots']
    queries=pd.read_csv(path);snap=pd.read_csv(sfile,keep_default_na=False)
    allq=[]
    for row in cohort(stage):
        sid=row['session'];g=refs(sid)
        d=pd.read_csv(OUT/'blind'/stage/(sid+'.csv.gz'))
        mono=score_session(d[d.policy=='mono_immediate'].to_dict('records'),g,details=True)['logs']
        own={};claimed={};i=0
        for z in snap[snap.session==sid].itertuples():
            while i<len(mono) and mono[i]['block']<30*z.panel:
                event=mono[i];i+=1
                k=int(event['track']);y=event['witness']
                if k>=0 and y>=0 and k not in own:
                    own[k]=y
                    if y not in claimed:claimed[y]=k
            keys=set(map(int,str(z.tracks).split())) if z.tracks else set()
            v=queries[(queries.session==sid)&(queries.panel==z.panel)].copy()
            if v.empty:continue
            y=g['owner'][v.block.to_numpy(),v.branch.to_numpy()]
            v['source']=y
            v['known']=[value in claimed and claimed[value] in keys for value in y]
            for m in MODES:v[m+'_correct']=[value>=0 and claimed.get(value)==k for value,k in zip(y,v[m+'_track'])]
            allq.append(v)
    return pd.concat(allq)


def calibrate():
    d=labelled('dev')
    approved=set(read(OUT/'frozen_rules.json')['calibration_sessions'])
    d=d[(d.source>=0)&d.session.isin(approved)]
    rules={}
    for m in MODES:
        # Control the two opposing label errors separately; an overlapping band is assigned to DEFER.
        novel=d.loc[~d.known,m+'_score'];known=d.loc[d.known,m+'_score']
        low=float(known.quantile(.10));high=float(novel.quantile(.90))
        rules[m]=dict(new=min(low,high),reuse=max(low,high))
    save(OUT/'shared_gallery_rules.json',dict(thresholds=rules,calibration_n=len(d),known=int(d.known.sum()),
                            inputs=digest(OUT/'dev_shared_queries.csv.gz')))


def evaluate(stage):
    d=labelled(stage);rules=read(OUT/'shared_gallery_rules.json')['thresholds'];rows=[]
    for (co,sid),g in d.groupby(['cohort','session']):
        for m in MODES:
            t=rules[m];k=g.known.to_numpy();label=g.source.to_numpy()>=0
            v=g[m+'_score'].to_numpy();a=np.where(v>=t['reuse'],'REUSE',np.where(v<t['new'],'NEW','DEFER'))
            for cls,mask in [('known',k&label),('unregistered',~k&label),('unresolved',~label)]:
                counts=Counter(a[mask])
                rows.append(dict(session=sid,cohort=co,mode=m,reference=cls,queries=int(mask.sum()),reuse=counts['REUSE'],
                      new=counts['NEW'],defer=counts['DEFER'],exact_reuse=int(np.sum(mask&(a=='REUSE')&g[m+'_correct'].to_numpy()))))
    pd.DataFrame(rows).to_csv(OUT/(stage+'_shared_confusion.csv'),index=False)
    auc=[]
    for co,v in d[d.source>=0].groupby('cohort'):
        for m in MODES:
            auc.append(dict(cohort=co,mode=m,known=int(v.known.sum()),unregistered=int((~v.known).sum()),auc=roc_auc_score(v.known,v[m+'_score']),
                            ap_known=average_precision_score(v.known,v[m+'_score']),ap_unregistered=average_precision_score(~v.known,-v[m+'_score'])))
    pd.DataFrame(auc).to_csv(OUT/(stage+'_shared_discrimination.csv'),index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',choices=['blind','calibrate','score']);p.add_argument('--split',default='dev');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.job=='blind':blind(a.split,a.workers)
    elif a.job=='calibrate':calibrate()
    else:evaluate(a.split)
