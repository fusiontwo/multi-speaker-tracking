"""Rescore all available RTTMs and compare genuine per-recording posterior tensors."""
import csv
import math
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from study import HERE, STACKS, original, manifest, sha, dump, load, now
sys.path.insert(0,str(HERE.parent))
from nemotron import segments, activity

def measure(row,path):
    start,end=row['offset'],row['offset']+row['duration']
    uid=path.stem
    gold,hyp=(segments(p,start,end) for p in [Path(row['rttm_filepath']),path])
    edges=np.unique([start,end,*(t for a,b,_ in gold+hyp for t in (a,b)),*np.arange(start,end,60.)])
    w=np.diff(edges)
    r,h=activity(gold,edges),activity(hyp,edges)
    common=(r.T*w)@h
    ri,hi=linear_sum_assignment(-common)
    nr,nh=r.sum(1),h.sum(1)
    correct=(r[:,ri]*h[:,hi]).sum(1)
    frames=np.array([nr,np.maximum(nr-nh,0),np.maximum(nh-nr,0),np.minimum(nr,nh)-correct]).T*w[:,None]
    ref,miss,fa,conf=frames.sum(0).tolist()
    bins=np.zeros((int(math.ceil(row['duration']/60)),4))
    np.add.at(bins,((edges[:-1]-start)//60).astype(int),frames)
    return dict(uid=uid,reference_s=ref,miss_s=miss,false_alarm_s=fa,confusion_s=conf,error_s=miss+fa+conf,
                DER_percent=100*(miss+fa+conf)/ref,ref_speakers=r.shape[1],hyp_speakers=h.shape[1],
                count_correct=r.shape[1]==h.shape[1],rttm_sha256=sha(path)),bins

def scan(name,folder):
    if name.endswith('-repeat'):
        log=(folder/'inference.log').read_text()
        assert 'GPU available: True (cuda), used: True' in log and 'Using bfloat16 Automatic Mixed Precision' in log
    item=load(folder/'score.json')
    rows={}; ts=None
    meta=torch.load(folder/'predictions.pt',mmap=True,map_location='cpu',weights_only=True)
    ids=meta['metadata']['recording_ids']
    assert len(ids)==len(set(ids))==len(meta['predictions'])==16
    preds=dict(zip(ids,meta['predictions']))
    assert meta['metadata']['output_subsampling_factor']==1
    for row in manifest(folder):
        uid=Path(row['audio_filepath']).stem
        r,b=measure(row,folder/'rttm'/(uid+'.rttm'))
        p=preds[uid].contiguous(); assert p.shape[0]==1 and p.shape[2]==8
        import hashlib
        r['posterior_sha256']=hashlib.sha256(memoryview(p.numpy()).cast('B')).hexdigest()
        r['posterior_shape']=list(p.shape)
        rows[uid]=r
        if uid=='TS3003c':ts=b
    ref=sum(r['reference_s'] for r in rows.values())
    for metric,field in [('DER_percent','error_s'),('miss_percent','miss_s'),('false_alarm_percent','false_alarm_s'),('confusion_percent','confusion_s')]:
        assert math.isclose(100*sum(r[field] for r in rows.values())/ref,item[metric],abs_tol=1e-7)
    assert 100*sum(r['count_correct'] for r in rows.values())/16==item['SCA_percent']
    assert sum(abs(r['ref_speakers']-r['hyp_speakers']) for r in rows.values())/16==item['speaker_count_MAE']
    return item,rows,ts

def pair(a,b):
    (sa,ra,ba),(sb,rb,bb)=a,b
    total=sum(r['reference_s'] for r in ra.values()); by_uid={}
    for uid in ra:
        x,y=ra[uid],rb[uid]
        d={k:x[k]-y[k] for k in ['error_s','miss_s','false_alarm_s','confusion_s','DER_percent','hyp_speakers']}
        d.update(contribution_pp=100*d['error_s']/total,identical_rttm=x['rttm_sha256']==y['rttm_sha256'],
                 identical_posterior=x['posterior_shape']==y['posterior_shape'] and x['posterior_sha256']==y['posterior_sha256'])
        by_uid[uid]=d
    diff=ba-bb; errs=diff[:,1:].sum(1); assert np.isclose(errs.sum(),by_uid['TS3003c']['error_s'])
    return dict(delta_DER_pp=sa['DER_percent']-sb['DER_percent'],delta_SCA_pp=sa['SCA_percent']-sb['SCA_percent'],
                identical_rttms=sum(v['identical_rttm'] for v in by_uid.values()),identical_posteriors=sum(v['identical_posterior'] for v in by_uid.values()),
                per_recording=by_uid,TS3003c_top_error_bins=[dict(start_s=int(i)*60,end_s=min(int(i+1)*60,2570),
                delta_error_s=float(errs[i]),delta_miss_s=float(diff[i,1]),delta_false_alarm_s=float(diff[i,2]),
                delta_confusion_s=float(diff[i,3])) for i in np.argsort(-np.abs(errs),kind='stable')[:5]])

def main():
    torch.set_num_threads(1)
    sources={s:original(s) for s in STACKS}
    for s in STACKS:
        folder=HERE/(s+'-repeat')
        if (folder/'complete.json').exists():sources[s+'-repeat']=folder
    data={k:scan(k,v) for k,v in sources.items()}
    comparisons={}
    for l,r in [('A','B'),('A-repeat','A'),('B-repeat','B'),('A-repeat','B-repeat')]:
        if l in data and r in data: comparisons[l+' minus '+r]=pair(data[l],data[r])
    doc=dict(updated_utc=now(),score={k:v[0] for k,v in data.items()},per_recording={k:v[1] for k,v in data.items()},comparisons=comparisons)
    filename='baseline' if len(sources)==2 else 'results'
    dump(HERE/(filename+'.json'),doc)
    tmp=HERE/(filename+'-recordings.csv.pending')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['run',*next(iter(data['A'][1].values()))]); writer.writeheader()
        for name,(_,rows,_) in data.items():
            writer.writerows(dict(run=name,**r) for r in rows.values())
    tmp.replace(HERE/(filename+'-recordings.csv'))
    from report import write_report
    write_report(doc,filename)
if __name__=='__main__': main()
