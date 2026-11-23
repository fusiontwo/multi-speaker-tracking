"""Within-device diagnostics of half-window feature repeatability on real meetings."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.signal import stft

from evaluation.io import read_jsonl,load_audio
from experiments.reanalysis.census import OUT
from experiments.reanalysis.observations import MANIFEST,interval


def features(x):
    _,_,z=stft(x.T,16000,window='hann',nperseg=256,noverlap=128,boundary=None,padded=False)
    z=z[:,1:65]
    mags=abs(z)**2
    scm=np.einsum('cft,dft->fcd',z,z.conj())/z.shape[-1]
    eig=np.linalg.eigvalsh(scm)
    out={}
    for a,b in combinations(range(len(x.T)),2):
        cross=z[a]*z[b].conj();phase=cross/(1e-12+abs(cross))
        coh=abs(cross.mean(-1))**2/(1.e-18+mags[a].mean(-1)*mags[b].mean(-1))
        # Preserve original frequencies and paired mic orientation. Raise no physical DOA claim.
        spectrum=np.zeros(129,complex);spectrum[1:65]=phase.mean(-1)
        gcc=np.fft.irfft(spectrum,256)
        candidate=np.arange(-8,9)
        lag=candidate[np.argmax(abs(gcc[candidate%256]))]
        out[a,b]=(phase.mean(-1),10*np.log10((mags[a].mean()+1e-15)/(mags[b].mean()+1e-15)),lag,coh.mean())
    return out,float(np.mean(eig[:,-1]/np.maximum(eig.sum(-1),1e-17)))


def main():
    u=pd.read_csv(OUT/'utterances.csv.gz').query("dataset=='notsofar' and split=='test'")
    timeline=pd.read_csv(OUT/'concurrency.csv.gz').query("dataset=='notsofar' and split=='test'")
    native={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar'}
    rows=[]
    for sid,g in u.groupby('session'):
        s=native[sid];r=next(x for x in s['recordings'] if x['recording']==g.recording.iat[0])
        events=timeline[timeline.session==sid]
        chosen=set()
        # First eligible one-second turn-centred observation in each overlap stratum per meeting.
        for v in g[g.duration.ge(1.05)].sort_values(['start','utterance_id']).itertuples():
            a=round((v.start+v.end-1)/2*16000)/16000;b=a+1
            weights=(np.minimum(events.end,b)-np.maximum(events.start,a)).clip(lower=0)
            if abs(weights.sum()-1)>1.e-5: continue
            overlap=weights[events.concurrency.ge(2)].sum()
            k='solo' if overlap<1e-6 else 'mixed' if overlap<.75 else '≥75%'
            if k in chosen:continue
            chosen.add(k)
            x,sr=load_audio(r,a,b)
            assert x.shape==(16000,7) and sr==16000
            left,l=features(x[:8000]);right,h=features(x[8000:])
            for (i,j),(p,ild,lag,coh) in left.items():
                q,ild2,lag2,coh2=right[i,j]
                rows.append(dict(session=sid,group=v.group,utterance_id=v.utterance_id,ground_truth_speaker=v.ground_truth_speaker,
                              recording=r['recording'],start=a,end=b,subset=f'{i},{j}',overlap_ratio=overlap,stratum=k,
                              ipd_circular_change_deg=np.mean(abs(np.angle(p*q.conj(),deg=True))),ild_change_db=abs(ild-ild2),
                              gcc_lag_change_samples=abs(lag-lag2),coherence=(coh+coh2)/2,scm_top_fraction=(l+h)/2))
            if len(chosen)==3:break
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'spatial_stability_pairs.csv.gz',index=False)
    out=[]
    # Average pairs first so a seven-channel array supplies one observation per window.
    v=frame.groupby(['session','group','stratum','utterance_id'],as_index=False).mean(numeric_only=True)
    for k,g in v.groupby('stratum'):
        for metric in ['ipd_circular_change_deg','ild_change_db','gcc_lag_change_samples','coherence','scm_top_fraction']:
            out.append(dict(stratum=k,metric=metric,**interval(g,metric)))
    pd.DataFrame(out).to_csv(OUT/'spatial_stability.csv',index=False)


if __name__=='__main__':
    main()
