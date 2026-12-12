import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'recipes'))
import lseend_internals_20261202 as official
import numpy as np
import soundfile as sf
import torch
from datasets import feature as F

RATE = 8000
SAMPLES = RATE * 300
DATA = official.PF / 'data-dev'


def background_pool(wave):
    good = np.ones(len(wave), dtype=bool)
    for line in (DATA / 'segments').read_text().splitlines():
        _, uid, a, b = line.split()
        if uid == 'IB4002':
            good[max(0, int(float(a)*RATE)-2000):int(float(b)*RATE)+2000] = False
    starts = np.flatnonzero(np.diff(np.r_[False,good,False].astype(int))==1)
    ends = np.flatnonzero(np.diff(np.r_[False,good,False].astype(int))==-1)
    chunks = []
    for a,b in zip(starts,ends):
        if b-a >= RATE//2:
            x = wave[a:b].copy()
            taper = np.linspace(0,1,80)
            x[:80] *= taper
            x[-80:] *= taper[::-1]
            chunks.append(x)
    return np.concatenate(chunks)


def main():
    model,cfg=official.build()
    ds=official.dataset(cfg)
    index={uid:i for i,(uid,*_) in enumerate(ds.chunk_indices)}
    labels={}
    for uid in ('IB4001','IB4002'):
        _,ref,r=ds[(index[uid],0)]
        assert r==uid
        labels[uid]=ref[:3000].numpy().astype(bool)
    d=cfg['data']
    def measure(w,uid):
        spec=F.stft(w,d['feat']['win_length'],d['feat']['hop_length'])
        feat=F.splice(F.transform(spec,d['feat_type']),d['context_recp'])
        feat,_=F.subsample(feat,np.zeros((len(feat),1)),d['subsampling'])
        logits,emb,_=official.run(model,torch.from_numpy(feat).float())
        activity=logits[:,1:-1]>0
        ref=labels[uid]
        assert len(ref)==len(emb)
        solo=ref.sum(1)==1
        by_speaker=[emb[solo & col].mean(0) for col in ref.T if (solo & col).any()]
        pairs=[official.cos(a,b) for a,b in itertools.combinations(by_speaker,2)]
        sec=activity.sum(0)/10
        return dict(pairs=pairs, mean_cos=float(np.mean(pairs)),seconds_per_head=sec.tolist(),
                    active_heads_for_1s=int((sec>=1).sum()), solo_frames=int(solo.sum()),
                    logits_sha256=hashlib.sha256(logits.tobytes()).hexdigest())
    normal,rate=sf.read(DATA/'IB4001.wav',frames=SAMPLES)
    problem,rate2=sf.read(DATA/'IB4002.wav')
    assert rate==rate2==RATE
    noise=background_pool(problem)
    target_rms=np.sqrt(np.mean(normal**2))*10**(-7.5/20)
    arms=dict(original=measure(normal,'IB4001'),zero_control=measure(normal+np.zeros_like(normal),'IB4001'),
              IB4002_original=measure(problem[:SAMPLES],'IB4002'))
    assert arms['original']==arms['zero_control']
    white=np.random.default_rng(0).normal(size=SAMPLES)
    for name,values in [('IB4002_background',np.resize(noise,SAMPLES)),('equal_energy_white',white)]:
        added=values*(target_rms/np.sqrt(np.mean(values**2)))
        arms[name]=measure(normal+added,'IB4001')
        arms[name]['mean_cos_shift']=arms[name]['mean_cos']-arms['original']['mean_cos']
        arms[name]['added_rms']=float(np.sqrt(np.mean(added**2)))
    out=dict(background_pool_seconds=len(noise)/RATE,requested_added_ratio_db=7.5,
             arms=arms,criterion_met=arms['IB4002_background']['mean_cos_shift']>=0.25)
    (HERE/'result.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()
