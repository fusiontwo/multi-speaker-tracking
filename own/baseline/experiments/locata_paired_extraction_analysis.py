"""Matched acoustic diagnostics for two extractors on identical complete LOCATA recordings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import soundfile as sf
from evaluation.io import digest,read_jsonl
from experiments.locata_recovery_analysis import estoi,shifted
from experiments.figures import plt,save,ci

OUT=Path('results/metrics/locata_patse_paired_room')
ARRAY=Path('results/metrics/locata_arraydps')


def main():
    scores=pd.DataFrame(read_jsonl(ARRAY/'targets.jsonl')).set_index(['session','speaker'])
    runs=read_jsonl(ARRAY/'sessions.jsonl')
    rows=[]
    for session in runs:
        name=session['session']
        folder=OUT/name
        done=json.loads((folder/'complete.json').read_text())
        if done['protocol_sha256']!=digest(OUT/'protocol.json') or done['input_sha256']!=session['audio_sha256']:
            raise ValueError('Invalid extraction provenance')
        source=Path(session['recordings'][0]['audio_paths'][0]).parent
        for pred in done['targets']:
            speaker=pred['speaker'];path=folder/(speaker+'.wav')
            if pred['sha256']!=digest(path):raise ValueError('Extracted source changed')
            wave,sr=sf.read(path)
            if sr!=16000:raise ValueError('Unexpected PATSE sample clock')
            dry,fs=sf.read(source/f'audio_source_{speaker}.wav')
            if fs!=48000:raise ValueError('Unexpected playback clock')
            row=scores.loc[(name,speaker),:].to_dict()
            up=resample_poly(wave,1,2)
            for key,offset in [('raw',0),('raw_minus5ms',-240),('raw_plus5ms',240)]:
                ref=shifted(dry,int(row['delay_samples'])+offset)
                row['patse'+key[3:]]=estoi(ref,up)
            rows.append(dict(session=name,speaker=speaker,**row,
                patse_gain=row['patse']-row['raw'],patse_target_s=pred['seconds'],
                patse_prep_session_s=done['prep_seconds'],patse_peak_gpu_bytes=pred['peak_cuda_allocated_bytes']))
    t=pd.DataFrame(rows)
    if len(t)!=len(scores) or t.duplicated(['session','speaker']).any():raise ValueError('Incomplete matched cohort')
    t.to_csv('results/tables/locata_paired_extractors.csv',index=False)
    test=t[t.split=='eval'].copy()
    test['upper_gain']=np.maximum.reduce([test.patse_gain,test.gain,np.zeros(len(test))])
    test['best_action']=test[['raw','arraydps','patse']].idxmax(axis=1)
    summary={}
    for k in ['raw','arraydps','patse','gain','patse_gain','upper_gain']:
        avg,lo,hi=ci(test,k,'session')
        summary[k]=dict(mean=avg,ci_low=lo,ci_high=hi)
    summary.update(targets=len(test),recordings=test.session.nunique(),
        per_target_best=test.best_action.value_counts().to_dict(),
        patse_improved=int((test.patse_gain>0).sum()),array_improved=int((test.gain>0).sum()),
        both_improved=int(((test.gain>0)&(test.patse_gain>0)).sum()),
        patse_only=int(((test.gain<=0)&(test.patse_gain>0)).sum()),
        array_only=int(((test.gain>0)&(test.patse_gain<=0)).sum()),
        neither=int(((test.gain<=0)&(test.patse_gain<=0)).sum()),
        patse_minus5_gain=float((test.patse_minus5ms-test.raw_minus5ms).mean()),
        patse_plus5_gain=float((test.patse_plus5ms-test.raw_plus5ms).mean()),
        scope='Whole reference source tracks, oracle source count/directions, playback references, fixed protocol. ArrayDPS has one blind 400-step sample with optimal output identity. Local PATSE used 28 supervised updates and measured direction per target. The oracle includes leaving the raw channel unchanged. Equal model training and deployment budgets were not available.',
        code_sha256=digest(__file__),protocol_sha256=digest(OUT/'protocol.json'))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.15,2.7),layout='constrained',gridspec_kw={'width_ratios':[1.3,1]})
    colors={2:'#286f85',3:'#cd8150',4:'#6a6295'}
    for n,g in test.groupby('source_count'):
        ax.scatter(g.gain,g.patse_gain,s=21,alpha=.9,facecolor=colors[n],edgecolor='white',linewidth=.4,label=f'{n} sources')
    ax.axhline(0,color='#777',lw=.8);ax.axvline(0,color='#777',lw=.8)
    ax.set_xlabel('ArrayDPS ΔeSTOI');ax.set_ylabel('PATSE pilot ΔeSTOI')
    ax.legend(frameon=False,fontsize=7,loc='best')
    names=['Raw','ArrayDPS','PATSE pilot','Oracle']
    for j,k in enumerate(['raw','arraydps','patse','upper_gain']):
        if k=='upper_gain':
            a=test.assign(upper=test.raw+test.upper_gain)
            v,l,h=ci(a,'upper','session')
        else:
            v,l,h=ci(test,k,'session')
        bx.errorbar(j,v,yerr=[[v-l],[h-v]],fmt='o',color='#286f85',capsize=3)
    bx.set_xticks(range(4),names,rotation=14);bx.set_ylabel('Whole-source eSTOI');bx.grid(axis='y',alpha=.18)
    save(fig,'locata_acoustic_complementarity','Paired changes in extended STOI for 39 sources across 13 static LOCATA evaluation recordings. Each point is one complete source signal. ArrayDPS uses one sample and an oracle source count. PATSE uses an oracle direction and a limited locally trained checkpoint. The right panel reports mean eSTOI with recording-bootstrap 95% intervals. The analysis oracle can retain the unprocessed signal for each source. These scores measure reconstruction against registered playback audio.',t)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
