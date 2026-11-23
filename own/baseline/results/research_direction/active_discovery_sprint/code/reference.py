"""Evaluation only. Attribute candidate waveforms without fitting an ID permutation to future decisions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import soundfile as sf
from common import MANIFEST, OUT, SCRATCH, cohort, digest, save
from signals import FS, envelope, stft

def activity(row,n):
    ordered=sorted(row['utterances'],key=lambda u:u['start'])
    people=list(dict.fromkeys(u['speaker'] for u in ordered))
    grid=np.zeros((n,100,len(people)),bool)
    first={}; files={}
    for u in ordered:
        k=people.index(u['speaker']);first.setdefault(k,float(u['start']))
        files[k]=u.get('close_talk_path')
        lo=max(0,int(np.ceil(100*u['start']-.5)));hi=min(n*100,int(np.ceil(100*u['end']-.5)))
        grid.reshape(-1,len(people))[lo:hi,k]=True
    firsts=np.array([first[k] for k in range(len(people))])
    overlap_first=[]
    for k,t in enumerate(firsts):
        start=max(0,int(np.ceil(100*t-.5)))
        f=grid.reshape(-1,len(people))[start:start+100]
        overlap_first.append(np.sum(f[:,k]&(f.sum(1)>=2))>=20)
    uem=np.zeros(n,bool)
    for a,b in row['uem']:
        uem|=(np.arange(n)+.5>=a)&(np.arange(n)+.5<b)
    return grid, firsts, files, overlap_first, uem


def normalized(x):
    x=x.astype('float32')
    x=x-x.mean(axis=-1,keepdims=True)
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),.01)


def correlations(query,ct):
    # Synchronized close-talk tracks are evaluation witnesses, not clean sources. Allow one 40 ms frame of offset.
    vals=[]
    for shift in [-1,0,1]:
        qa=query[...,max(0,shift):25+min(0,shift)]
        ca=ct[...,max(0,-shift):25+min(0,-shift)]
        vals.append(np.einsum('nbft,nkft->nbk',normalized(qa),normalized(ca))/qa.shape[2])
    return np.max(vals,axis=0)


def evaluate(row):
    sid=row['session']
    with np.load(SCRATCH/(sid+'.npz')) as f:q=f['env']
    n=len(q)
    grid,first,files,initial_overlap,uem=activity(row,n)
    coverage=grid.mean(1)
    ct=np.zeros((n,len(files),12,25),dtype='float16')
    found=[]
    for k,path in files.items():
        if not path or not Path(path).is_file():continue
        x,sr=sf.read(path,dtype='int16')
        if sr!=FS or len(x)<n*FS or x.ndim!=1:continue
        for i in range(n):ct[i,k]=envelope(stft(x[i*FS:(i+1)*FS,None])[:,0])
        found.append(k)
    corr=correlations(q,ct)
    for k in set(files)-set(found):corr[:,:,k]=-2
    # No overwriting a first publication using a future Hungarian assignment.
    # -1 is unlabelled silence; -2 is unresolved speaker ownership.
    owner=np.full((n,2),-2,int);kind=np.full((n,2),'ambiguous',dtype='<U12')
    top=corr.argmax(2)
    ordered=np.sort(corr,axis=2);best=ordered[:,:,-1]
    margin=best-ordered[:,:,-2] if len(files)>1 else np.full_like(best,1.)
    for i in range(n):
        active=np.flatnonzero(coverage[i]>=.20)
        solo=np.flatnonzero(coverage[i]>=.55)
        if grid[i].any(1).sum()<10:
            owner[i]=-1;kind[i]='silence';continue
        # A stable sole annotated speaker identifies the mono stream, but a spatially filtered output may be empty.
        # The secondary always needs its own acoustic witness, even in an annotated singleton.
        if len(solo)==1 and np.sum(coverage[i]>.10)==1:
            owner[i,0]=solo[0];kind[i,0]='solo'
        for branch in [0,1]:
            if owner[i,branch]!=-2:continue
            k=top[i,branch]
            if k in active and best[i,branch]>=.35 and margin[i,branch]>=.08:
                owner[i,branch]=k;kind[i,branch]='ct'
    data=dict(owner=owner,kind=kind,coverage=coverage.astype('float32'),uem=uem,
              concurrent=(grid.sum(2)>=2).mean(1)>=.20,any_voice=grid.any(2).mean(1)>=.20,
              first=first,initial_overlap=np.array(initial_overlap),ct_top=top,ct_corr=best,ct_margin=margin)
    destination=SCRATCH/(sid+'.ref.npz');np.savez_compressed(destination,**data)
    save(OUT/'reference_receipts'/(sid+'.json'),dict(session=sid,annotation=row['annotation_sha256'],ct_files={str(k):digest(files[k]) for k in found},
            missing_ct=len(files)-len(found),feature_env_shape=list(q.shape),reference_sha256=digest(destination)))
    return sid


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',required=True);p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1);a=p.parse_args()
    raw={r['session']:r for r in map(json.loads,MANIFEST.open()) if r['dataset']=='notsofar' and r['split']==a.split}
    for r in cohort(a.split)[a.shard::a.shards]:
        print(evaluate(raw[r['session']]),flush=True)
