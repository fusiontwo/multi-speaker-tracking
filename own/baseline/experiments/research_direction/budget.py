"""Matched-action replay without GT-conditioned extraction. Maximize net exact lexical recovery."""
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
import soundfile as sf
import webrtcvad

from .common import OLD, OUT, read, recording, sessions

ACTIONS=['channel1','spatialnet','mca']


def choose_oracle(cost,net,cap):
    c=cost.ravel();u=net.ravel()
    n,k=cost.shape
    limits=[LinearConstraint(c,0,cap),LinearConstraint(np.repeat(np.eye(n),k,axis=1),0,1)]
    opts=dict(integrality=np.ones(len(c)),bounds=Bounds(0,1),options={'mip_rel_gap':0})
    fit=milp(-u.astype(float),constraints=limits,**opts)
    assert fit.success
    best=round(-fit.fun)
    fit=milp(c,constraints=limits+[LinearConstraint(u,best,best)],**opts)
    assert fit.success
    return np.argwhere(fit.x.reshape(n,k)>.5)


def probe(meta,rec,threshold):
    started=perf_counter();a=round(meta['start']*16000);b=a+round(meta['duration']*16000)
    x=np.stack([sf.read(p,start=a,stop=b,dtype='int16')[0] for p in rec['audio_paths']],axis=-1)
    hann=np.hanning(512).astype('f')
    vad=webrtcvad.Vad(2);hot=False
    for block in x.reshape(-1,16000,7):
        mono=np.ascontiguousarray(block[:,0]);v=np.mean([vad.is_speech(fr.tobytes(),16000) for fr in mono.reshape(-1,320)])
        frames=np.lib.stride_tricks.sliding_window_view(block,512,axis=0)[::256]
        spec=np.fft.rfft(frames*hann,axis=-1).transpose(0,2,1)[:,4:100,:]
        vals=np.linalg.eigvalsh(np.einsum('tfc,tfd->fcd',spec.conj(),spec))
        hot |= v>=.6 and np.median(vals[:,-2]/np.maximum(vals.sum(1),1e-9))>=threshold
    return hot,perf_counter()-started


def main():
    costs=pd.read_csv(OLD/'matched_cost.csv').query("dataset=='notsofar'").copy()
    charged=pd.read_csv(OLD/'mca_charged_cost.csv').set_index('case')
    ix=costs.action.eq('mca')
    costs.loc[ix,'seconds']=costs.loc[ix,'case'].map(charged.warm_component_seconds)
    corpus=sessions();records=[]
    for case in sorted(costs.case.unique()):
        m=read(OLD/'matched'/f'{case:02}_mca.json')
        hot,elapsed=probe(m,recording(corpus[m['session']],m['recording']),read(OUT/'calibration.json')['thresholds']['rank'])
        records.append(dict(case=case,session=m['session'],high_rank_speech=hot,probe_s=elapsed))
    f=pd.DataFrame(records).sort_values('session')
    f.to_csv(OUT/'budget_inputs.csv',index=False)
    matrix=lambda key:costs.pivot(index='case',columns='action',values=key).loc[f.case,ACTIONS].to_numpy()
    c,g,d,wrong=(matrix(key) for key in ['seconds','gain','damage','false'])
    rows=[]
    for cap in [40,150,400,1000]:
        for policy in ['input rank',*ACTIONS,'oracle dynamic',*['oracle '+a for a in ACTIONS]]:
            used=float(f.probe_s.sum()) if policy=='input rank' else 0.
            if policy.startswith('oracle'):
                js=np.arange(3) if policy.endswith('dynamic') else np.array([ACTIONS.index(policy.split()[-1])])
                pick=[(i,js[j]) for i,j in choose_oracle(c[:,js],g[:,js]-d[:,js],cap)]
            else:
                choice=np.where(f.high_rank_speech,2,0) if policy=='input rank' else np.full(len(f),ACTIONS.index(policy))
                pick=[]
                for i,j in enumerate(choice):
                    if used+c[i,j]<=cap:
                        pick.append((i,j));used+=c[i,j]
            elapsed=sum(c[i,j] for i,j in pick)+(float(f.probe_s.sum()) if policy=='input rank' else 0.)
            assert elapsed<=cap+1e-7
            gain,damage,w=[int(sum(t[i,j] for i,j in pick)) for t in (g,d,wrong)]
            rows.append(dict(cap=cap,policy=policy,cost=elapsed,gain=gain,damage=damage,net=gain-damage,changed_wrong=w,
                             selected=' '.join(f'{f.iloc[i].session}/{ACTIONS[j]}' for i,j in pick)))
    pd.DataFrame(rows).to_csv(OUT/'budget.csv',index=False)


if __name__=='__main__':
    main()
