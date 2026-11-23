"""Postprocessor on fixed blind 1 s blocks. Input contains only audio features and estimated activity."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .common import OUT, digest, plan, read, save

MODES = ('acoustic','spatial','fusion')
def unit(v):
    return v / max(np.linalg.norm(v),1e-9)


def vectors(feats):
    """Block-end causal centering. Cold start uses the raw x-vector for the first block."""
    running = np.zeros(feats['xvec'].shape[1])
    count = 0
    for x,p,v in zip(feats['xvec'],feats['ipd'],feats['vad']):
        a = unit(x - running/max(count,1))
        if v >= .6:
            running += x
            count += 1
        yield np.r_[a, unit(p)]


def affinities(query, gallery, dim):
    if not gallery:
        return {}
    q, p = query[:dim],query[dim:]
    scores = {}
    for key, v in gallery.items():
        a, s = float(q @ unit(v[:dim])),float(p @ unit(v[dim:]))
        scores[key] = (a,s,.5*(a+s))
    return scores


def winner(scores, j):
    if not scores:
        return '', -2.
    key = max(sorted(scores),key=lambda k:scores[k][j])
    return key,scores[key][j]


def process(sid, feats, segments, rule):
    times=np.arange(len(feats['vad']))+.5
    active=[set() for _ in times]
    for seg in segments:
        for i in np.flatnonzero((times>=seg['start']) & (times<seg['end'])):
            active[i].add(str(seg['speaker']))
    dim=feats['xvec'].shape[1]
    gallery, novel, pending = {},{},[]
    out=[]
    for i,(q,slots,v,rank) in enumerate(zip(vectors(feats),active,feats['vad'],feats['rank'])):
        scores=affinities(q,gallery,dim)
        row=dict(session=sid,block=i,base='|'.join(sorted(slots)),gallery='|'.join(sorted(gallery)),vad=v,rank=rank)
        for j,m in enumerate(MODES):
            row[m],row[m+'_score']=winner(scores,j)
        row.update(proposal='',emit='',birth=False)
        if rule and v>=.6 and (not slots or (len(slots)==1 and rank>=rule['rank'])):
            row['proposal']='gap' if not slots else 'overlap'
            other = {k:t for k,t in scores.items() if k not in slots}
            other.update(affinities(q,novel,dim))
            key,sim=winner(other,2)
            if key and sim>=rule['fusion']:
                row['emit']=key
                if key in novel:
                    novel[key]+=q
            else:
                pending=[(t,z) for t,z in pending if i-t<=30]
                opts={str(t):z for t,z in pending if i-t>=2}
                match,score=winner(affinities(q,opts,dim),2)
                if match and score>=rule['fusion']:
                    key='N'+str(len(novel)+1)
                    novel[key]=opts[match]+q
                    row.update(emit=key,birth=True)
                    pending=[(t,z) for t,z in pending if t!=int(match)]
                else:
                    pending.append((i,q.copy()))
        if len(slots)==1 and v>=.6:
            key=next(iter(slots))
            gallery[key]=gallery.get(key,0)+q
        out.append(row)
    return out


def run(cache, stage):
    receipt = {x['session']:x for x in read(OUT/'feature_receipt.json')['sources']}
    rule=None if stage=='dev' else read(OUT/'calibration.json')['thresholds']
    rows=[]
    cohort=plan()[:4] if stage=='dev' else plan()
    timings={}
    for sid,name,path in cohort:
        data=read(path)
        assert data['inputs']==receipt[sid]['inputs'] and data['native_recording']==name
        assert data['model']=='e17ed3e672e7b2430b0efe72dee44f871ff232061b1e4d20db9b85e9b9bf8360'
        with np.load(cache/(sid+'.npz')) as f: feats=dict(f)
        t=perf_counter(); rows.extend(process(sid,feats,data['segments'],rule)); timings[sid]=perf_counter()-t
    dst=OUT/('dev_candidates.csv.gz' if stage=='dev' else 'blind_decisions.csv.gz')
    pd.DataFrame(rows).to_csv(dst,index=False,compression={'method':'gzip','mtime':0})
    save(OUT/(stage+'_decision_receipt.json'),dict(file=digest(dst),seconds=timings,calibration=None if not rule else digest(OUT/'calibration.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['dev','blind']);p.add_argument('--cache',required=True,type=Path)
    a=p.parse_args();run(a.cache,a.stage)
