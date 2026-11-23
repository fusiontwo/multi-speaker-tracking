"""Evaluation-only simultaneous-source witness and controlled additive replay of real singletons.

The candidate algorithm never imports this module or sees the close-talk signals.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
import soundfile as sf

from common import CONFIG, MANIFEST, OUT, SCRATCH, cohort, digest, read, save
from reference import activity
from signals import BAND, FS, STEER, evidence, expit, stft, N, CIRC, envelope

def outputs(z,angles):
    mics=CONFIG['primary_mics']
    selected=STEER[:,mics,:][:,:,angles].conj().transpose(0,2,1)
    phase=z/np.maximum(np.abs(z),1e-4)
    ph=selected@phase/len(mics)
    mask=expit(15*(np.abs(ph[:,1])**2-np.abs(ph[:,0])**2))
    mask[:8]=mask[8:16].mean(axis=0);mask[116:]=mask[104:116].mean(axis=0)
    w=selected[:,1,:]/len(mics)
    def apply(x):
        primary=x[:,0]
        alt=mask*np.einsum('fm,fmt->ft',w,x)
        return np.stack([primary,alt],axis=1)
    return apply(z),apply


def attributes(y,c):
    # Conditional unique explained power. Conditioning on other wearers reduces common-room leakage.
    # Each per-frequency channel is length-normalized before ridge regression.
    q=y[BAND,:,1:100:2];x=c[BAND,:,1:100:2]
    p=(abs(q)**2).sum(2)
    cx=np.sqrt((abs(x)**2).sum(2)).clip(1.e-3)
    xn=x/cx[:,:,None]
    cov=xn@xn.conj().transpose(0,2,1)
    inv=np.linalg.inv(cov+.045*np.eye(cov.shape[1],dtype='complex64')[None])
    xy=xn@q.conj().transpose(0,2,1)
    fit=inv@xy
    partial=abs(fit)**2/np.maximum(inv.diagonal(axis1=1,axis2=2).real[:,:,None],1.e-4)
    weights=np.sqrt(np.maximum(p,1.e-4))
    weights/=weights.sum(0)[None,:]+1e-6
    unique=(partial/(p[:,None,:]+1.e-4)*weights[:,None,:]).sum(0).T
    coherence=(abs(xy)**2/(p[:,None,:]+1.e-4)*weights[:,None,:]).sum(0).T
    # Close-talk energy relative to other devices is a noisy measurement; it never defines ground truth by itself.
    energy=(cx**2).sum(0)
    rel=np.log(np.maximum(energy,1.)/max(energy.max(),1.))
    return np.stack([unique,coherence,np.broadcast_to(rel,unique.shape)],axis=1).astype('float32')


def scores(attr,method):
    unique=attr[...,0,:].clip(1.e-5)
    coherence=attr[...,1,:].clip(1.e-5)
    e=attr[...,2,:]
    if method=='coherence':return coherence
    if method=='unique':return unique
    if method=='near_field':return np.exp(.35*e)
    if method=='conditional_near':return unique*np.exp(.20*e)
    raise ValueError(method)


def load_audio(row,raw):
    a=np.stack([sf.read(row['files'][i],dtype='int16')[0] for i in CONFIG['primary_mics']],axis=1)
    n=len(a)//FS;grid,first,paths,_,_=activity(raw,n)
    channels=[]
    for i in range(len(paths)):
        path=paths[i]
        if not path: return a,None,grid
        c,sr=sf.read(path,dtype='int16')
        if sr!=FS or c.ndim!=1 or len(c)<n*FS:return a,None,grid
        channels.append(c[:n*FS])
    return a,np.stack(channels,axis=1),grid


def cut(x,i):
    return x[i*FS:(i+1)*FS]


def compute(row,raw,controls=True):
    sid=row['session'];a,c,grid=load_audio(row,raw);n=len(grid)
    with np.load(SCRATCH/(sid+'.npz')) as f:angles=f['angle'].astype(int);stored_env=f['env']
    attr=np.full((n,2,3,grid.shape[2]),np.nan,dtype='float32')
    if c is None:
        np.save(SCRATCH/(sid+'.ownership.npy'),attr)
        return []
    for i in range(n):
        q,_=outputs(stft(cut(a,i)),angles[i])
        if i in [1,n//2,n-1]:
            assert abs(envelope(q[:,0])-stored_env[i,0]).max()<=.008
            assert abs(envelope(q[:,1])-stored_env[i,1]).max()<=.008
        attr[i]=attributes(q,stft(cut(c,i)))
    np.save(SCRATCH/(sid+'.ownership.npy'),attr)
    rows=[]
    if not controls:return rows
    # Select well-covered reference singleton blocks, then combine two different speakers without ref-guiding the beam.
    cv=grid.mean(1);solo=(cv.max(1)>=.85)&((cv>.02).sum(1)==1)
    who=cv.argmax(1);rng=np.random.default_rng(CONFIG['seed']+int(sid.split('_')[-1]))
    available=np.flatnonzero(solo)
    if len(set(who[available]))<2:return rows
    for j in range(36):
        u=int(rng.choice(available));v=int(rng.choice(available[who[available]!=who[u]]))
        z1,z2=stft(cut(a,u)),stft(cut(a,v))
        # Set relative microphone-0 energies; time-frequency mask is inferred once from the mixture.
        energies=[np.sum(abs(z[BAND,0])**2) for z in [z1,z2]]
        db=[-6,0,6][j%3]
        scale=np.sqrt(energies[0]/max(energies[1],1e-6))*10**(db/20)
        z2*=scale;mix=z1+z2
        h=evidence(mix,CONFIG['primary_mics']);k=int(h.argmax())
        k2=int(np.argmax(np.where(np.roll(CIRC,k)>=CONFIG['minimum_peak_distance_bins'],h,-1)))
        q,fn=outputs(mix,[k,k2]);contrib=[fn(z1),fn(z2)]
        assert np.max(abs(q-contrib[0]-contrib[1]))<.06
        e=np.stack([(abs(x[BAND])**2).sum(axis=(0,2)) for x in contrib])
        frac=e/(e.sum(0)+1e-8)
        refmix=stft(cut(c,u))+scale*stft(cut(c,v))
        obs=attributes(q,refmix)
        for b in [0,1]:
            winner=int(frac[:,b].argmax())
            for m in ['unique','coherence','near_field','conditional_near']:
                sc=scores(obs[b],m);order=np.argsort(sc);hi,lo=order[-1],order[-2]
                rows.append(dict(session=sid,room=row['room'],cohort=row['cohort'],case=j,first_block=u,second_block=v,
                    level_db=db,branch=b,source0=int(who[u]),source1=int(who[v]),dominant=int((who[u],who[v])[winner]),
                    fraction=float(frac[winner,b]),method=m,predicted=int(hi),score=float(sc[hi]),
                    margin=float((sc[hi]-sc[lo])/(sc[hi]+1e-6)),distinct=int(frac[:,0].argmax()!=frac[:,1].argmax())))
    return rows


RAW={}
def worker(row):return compute(row,RAW[row['session']])


def run(stage,workers):
    global RAW
    RAW={s['session']:s for s in map(json.loads,MANIFEST.open()) if s['dataset']=='notsofar' and s['split']==stage}
    with ProcessPoolExecutor(workers) as ex:blocks=list(ex.map(worker,cohort(stage)))
    d=pd.DataFrame([row for v in blocks for row in v])
    d.to_csv(OUT/(stage+'_controlled_witness.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    print(stage,len(d),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',required=True);p.add_argument('--workers',type=int,default=3)
    args=p.parse_args();run(args.split,args.workers)
