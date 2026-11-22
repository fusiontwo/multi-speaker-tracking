"""Measured phase and level diagnostics on the verified synchronized WOLF array."""
import json
from pathlib import Path
from itertools import combinations
import time

import numpy as np
import pandas as pd
import soundfile as sf
from evaluation.datasets import ROOTS,wolf
from evaluation.io import digest,load_audio,write_jsonl
from experiments.figures import plt,save

OUT=Path('results/metrics/wolf_spatial')
PAPER=Path('docs/papers/wolf_corpus.pdf')
PAIRS=list(combinations(range(8),2))


def descriptors(samples):
    # One-second intervals, 1024 original samples per Hann window, 512-sample step.
    f=np.lib.stride_tricks.sliding_window_view(samples,1024,axis=0)[::512]*np.hanning(1024)
    spec=np.fft.rfft(f,axis=-1).transpose(0,2,1)
    freqs=np.fft.rfftfreq(1024,1/48000)
    selected=(freqs>=300)&(freqs<=4000)
    band=spec[:,selected,:]
    covariance=np.einsum('tfc,tfd->fcd',band,band.conj(),optimize=True)/len(band)
    eig=np.maximum(np.linalg.eigvalsh(covariance),0)
    total=eig.sum(1);valid=total>0
    dominance=float(np.mean(eig[valid,-1]/total[valid])) if valid.any() else None
    rows=[]
    for i,j in PAIRS:
        a,b=band[:,:,i],band[:,:,j]
        cross=a*b.conj()
        norm=abs(cross)
        unit=np.divide(cross,norm,out=np.zeros_like(cross),where=norm>0)
        counts=(norm>0).sum(0)
        keep=counts>0
        power_i=float(np.sum(abs(a)**2));power_j=float(np.sum(abs(b)**2))
        phase=float(np.mean(abs(unit.sum(0)[keep])/counts[keep])) if keep.any() else None
        ild=float(10*np.log10(power_i/power_j)) if min(power_i,power_j)>0 else None
        wide=np.zeros((len(unit),513),dtype=unit.dtype);wide[:,selected]=unit
        gcc=np.fft.irfft(wide.mean(0))
        peak=int(np.argmax(abs(gcc))) if abs(gcc).max()>0 else None
        lag=(peak if peak<=512 else peak-1024) if peak is not None else None
        rows.append(dict(first=i+1,second=j+1,IPD_concentration=phase,ILD_dB=ild,
                         GCC_PHAT_peak_lag_samples=lag,SCM_top_fraction=dominance))
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    issues=[]
    sessions=list(wolf(Path(ROOTS['wolf']),issues))
    arrays=[next(r for r in s['recordings'] if 'derived_view_of' in r) for s in sessions]
    if len(arrays)!=14:raise ValueError('Missing local array views')
    rows=[];integrity=[]
    write_jsonl(OUT/'sessions.jsonl',sessions)
    tick=time.perf_counter()
    for s,rec in zip(sessions,arrays):
        offsets=range(0,rec['frames']-48000+1,60*48000)
        paths=rec['audio_paths']
        for n,off in enumerate(offsets):
            x,sr=load_audio(rec,off/48000,off/48000+1)
            if x.shape!=(48000,8) or sr!=48000:raise ValueError('Unexpected ordered WOLF window')
            if n in [0,len(offsets)-1]:
                for i,p in enumerate(paths):
                    with sf.SoundFile(p) as f:
                        f.seek(off);orig=f.read(48000,dtype='float32')
                    np.testing.assert_array_equal(x[:,i],orig)
            for item in descriptors(x):
                rows.append(dict(session=s['session'],start_sample=off,rate=sr,**item))
        integrity.append(dict(session=s['session'],windows=len(offsets),frames=rec['frames'],
            ordered_paths=paths,verified_first_last_against_all_individual_members=True,
            members_sha256=[digest(p) for p in paths]))
        print(s['session'],len(offsets),'windows',flush=True)
    table=pd.DataFrame(rows)
    table.to_csv('results/tables/wolf_array_phase_features.csv',index=False)
    protocol=dict(sessions=len(sessions),member_files=len(arrays)*8,windows=sum(s['windows'] for s in integrity),
        pair_windows=len(table),pairs=28,native_rate=48000,split='unassigned',per_game=integrity,
        clock='Original equal-length PCM; channel number 1 to 8. No delay correction, resampling, head microphone or file modification.',
        metrics='1 s every 60 s from sample zero; Hann 1024, hop 512, original 48 kHz, 300–4000 Hz. IPD circular resultant over time averaged over available frequency bins; signed ILD from band energies; wide unbounded-frame GCC-PHAT peak; principal SCM eigenvalue divided by trace per bin.',
        wall_seconds=time.perf_counter()-tick,source_paper_sha256=digest(PAPER),source_url='https://publications.idiap.ch/publications/show/1914',
        scope='Unlabelled systematic samples; no coordinates, physical DOA, activity, split, SNR or task outcomes inferred.',code_sha256=digest(__file__))
    (OUT/'summary.json').write_text(json.dumps(protocol,indent=2)+'\n')
    by=table.groupby(['first','second'])[['IPD_concentration','ILD_dB']].median().reset_index()
    fig,axes=plt.subplots(1,2,figsize=(7,2.95),layout='constrained')
    for ax,key,title,cmap in zip(axes,['IPD_concentration','ILD_dB'],['IPD concentration','Signed level difference (dB)'],['viridis','RdBu_r']):
        v=np.full((8,8),np.nan)
        for item in by.to_dict('records'):v[item['first']-1,item['second']-1]=item[key]
        kwargs=dict(vmin=0,vmax=1) if key=='IPD_concentration' else dict(vmin=-np.nanmax(abs(v)),vmax=np.nanmax(abs(v)))
        art=ax.pcolormesh(np.arange(9)+.5,np.arange(9)+.5,v,cmap=cmap,edgecolors='white',linewidth=.25,**kwargs)
        ax.set_xticks(range(1,9));ax.set_yticks(range(1,9));ax.invert_yaxis();ax.set_aspect('equal')
        ax.set_xlabel('Second microphone');ax.set_ylabel('First microphone')
        ax.set_title(title)
        colorbar=fig.colorbar(art,ax=ax,shrink=.72)
        colorbar.solids.set_rasterized(False)
    save(fig,'wolf_measured_array_pairs','Median inter-channel phase concentration and signed level difference for the synchronized central WOLF microphone array. One second was sampled every minute in each of the 14 available games. The 28 physical pairs retain numerical channel order. The triangular display avoids duplicate pairs. These statistics describe the recordings without speaker activity or direction labels.',by)
    print('Total',protocol['windows'],protocol['pair_windows'])


if __name__=='__main__':
    main()
