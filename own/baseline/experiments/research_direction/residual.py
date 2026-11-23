"""Post-hoc sensitivity. Replace SCM rank with power outside a past estimated speaker subspace."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import soundfile as sf

from .common import OUT, plan, read, save, sessions
from .decisions import process
from .score import annotated, bootstrap, load


def power(sid, rec, feat, seg):
    pcm=np.stack([sf.read(p,dtype='int16')[0] for p in rec['audio_paths']],axis=-1)
    n=len(feat['vad'])
    t=np.arange(n)+.5
    slots=[set() for _ in t]
    for z in seg:
        for i in np.flatnonzero((t>=z['start'])&(t<z['end'])):slots[i].add(str(z['speaker']))
    hann=np.hanning(512).astype('f');templates={};out=np.full(n,np.nan)
    for i in range(n):
        if len(slots[i])!=1:continue
        key=next(iter(slots[i])); chunk=pcm[i*16000:(i+1)*16000]
        frames=np.lib.stride_tricks.sliding_window_view(chunk,512,axis=0)[::256]
        stft=np.fft.rfft(frames*hann,axis=-1).transpose(0,2,1)[:,4:100,:]
        c=np.einsum('tfc,tfd->fcd',stft,stft.conj())
        c=c/np.maximum(np.trace(c,axis1=1,axis2=2).real[:,None,None],1e-9)
        if key in templates:
            _,U=np.linalg.eigh(templates[key])
            u=U[:,:,-1]
            out[i]=np.median(1-np.einsum('fc,fcd,fd->f',u.conj(),c,u).real)
        if feat['vad'][i]>=.6:
            templates[key]=templates.get(key,0)+c
    return out


def main(cache):
    audio={r['session']:r for r in read(OUT/'audio_cohort.json')};p=plan();rule=read(OUT/'calibration.json')['thresholds'].copy()
    values={};timings={};rows=[]
    for sid,name,path in p:
        with np.load(cache/(sid+'.npz')) as f: feat=dict(f)
        tick=perf_counter()
        values[sid]=power(sid,audio[sid],feat,read(path)['segments'])
        timings[sid]=perf_counter()-tick
    dev,_=load('dev')
    d=dev[(dev.base_k==1)&(dev.ref_k==1)]
    threshold=float(np.nanquantile([values[z.session][z.block] for z in d.itertuples()],.9))
    rule['rank']=threshold
    for sid,name,path in p:
        with np.load(cache/(sid+'.npz')) as f: feat=dict(f)
        feat['rank']=np.nan_to_num(values[sid],nan=-1.)
        rows.extend(process(sid,feat,read(path)['segments'],rule))
    preds=pd.DataFrame(rows)
    path=OUT/'residual_blind.csv.gz'
    preds.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    # Score serialized decisions; test references do not enter the rule/calibration.
    preds=pd.read_csv(path,keep_default_na=False,dtype={k:str for k in ['base','gallery','emit','acoustic','spatial','fusion']})
    manifest=sessions()
    base=pd.read_csv(OUT/'scored_blocks.csv.gz',keep_default_na=False)
    scores=[];birth=[]
    for sid,v in preds.groupby('session'):
        if manifest[sid]['split']=='test':
            r,b=annotated(manifest[sid],v);scores+=r;birth+=b
    score=pd.DataFrame(scores)
    score['net']=score.gain.astype(int)-score.damage.astype(int)
    score['hit']=score.trial & score.missing_count
    cmp=score.merge(base[base.split=='test'][['session','block','gain','damage']],on=['session','block'],suffixes=('','_base'),validate='one_to_one')
    cmp['delta']=cmp.net-cmp.gain_base.astype(int)+cmp.damage_base.astype(int)
    cols=['trial','hit','gain','damage','damage_correct','birth']
    stats={c:int(score[c].sum()) for c in cols}
    save(OUT/'residual_summary.json',dict(threshold=threshold,finite_dev_bins=int(sum(np.isfinite(values[z.session][z.block]) for z in d.itertuples())),
            seconds=timings,net_per_meeting=bootstrap(score,'net'),delta_net_per_meeting=bootstrap(cmp,'delta'),
            persistent_tracks=sum(b['turns']>=2 for b in birth),**stats))
    score.groupby('session')[cols+['net']].sum().to_csv(OUT/'residual_by_session.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);main(p.parse_args().cache)
