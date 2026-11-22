"""Measure whether acoustic agreement predicts fixed-identity insertion on separately decoded streams."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from evaluation.io import digest, read_jsonl
from experiments.figures import plt, save as save_figure
from experiments.notsofar_word_attribution import NORMALIZE
from scripts.serial_experiments import save

M = Path('results/metrics')
SEP = M / 'notsofar_adapted_separation'
OUT = Path('results/failure_analysis/notsofar_word_consistency')
CFG = Path('configs/notsofar_word_consistency.json')
KEYS = ['speaker','start_time','end_time','words']


def read(p):
    return json.loads(p.read_text())


def load_words(run, cfg, mix_path):
    receipt = read(run/'complete.json')
    files = ['streams.json','words.jsonl','unmatched_words.jsonl']
    if any(digest(run/n)!=receipt['files'][n] for n in files):
        raise ValueError('Different hypotheses or insertion ledger')
    streams = read(run/'streams.json')['streams']
    if len(streams)<2 or not receipt['retained_audio']:
        return [], 'single stream' if len(streams)<2 else 'waveforms not retained'
    if digest(mix_path)!=receipt['ordered_audio_sha256'][0]:
        raise ValueError('Raw reference microphone changed')
    mixture,sr=sf.read(mix_path,dtype='float32')
    signals=[]; index={}
    for s in streams:
        path=run/('speaker_slot_'+str(s['slot'])+'.wav')
        if digest(path)!=s['waveform_sha256']:raise ValueError('Changed beamformed output')
        y,rate=sf.read(path,dtype='float32')
        if rate!=sr or y.shape!=mixture.shape or y.ndim!=1:raise ValueError('Waveform sample grid mismatch')
        index[s['estimated_identity']]=len(signals);signals.append(y)
    signals.append(mixture)
    def identity(w):
        return tuple(w[k] for k in KEYS)
    inserted=Counter(identity(w) for w in read_jsonl(run/'unmatched_words.jsonl') if w['action']=='enhanced')
    words=[dict(speaker=w['speaker'],start_time=w['start'],end_time=w['end'],words=t)
           for w in read_jsonl(run/'words.jsonl') for t in NORMALIZE(w['word']).split()]
    total=Counter(map(identity,words))
    if any(n>total[k] for k,n in inserted.items()):raise ValueError('Unmatched tokens absent from ASR')
    result=[]; minimum=round(cfg['minimum_window_s']*sr)
    for w in words:
        k=identity(w);a,b=np.rint(np.array([w['start_time'],w['end_time']])*sr).astype(int)
        width=min(len(mixture),max(minimum,b-a));center=(a+b)//2
        lo=max(0,min(len(mixture)-width,center-width//2));hi=lo+width
        x=np.stack([v[lo:hi] for v in signals]).astype(np.float64)
        x-=x.mean(axis=1,keepdims=True)
        energy=np.linalg.norm(x,axis=1)
        chosen=index[w['speaker']]
        reason=None
        if 0<inserted[k]<total[k]:reason='ambiguous identical token timestamps'
        elif np.any(energy==0):reason='zero energy'
        if reason:
            result.append(dict(**w,excluded=reason))
            continue
        norms=x/energy[:,None]
        corr=np.abs(norms@norms[chosen])
        result.append(dict(**w,excluded=None,insertion=bool(inserted[k]),
                           max_interstream_abs_correlation=float(np.delete(corr[:-1],chosen).max()),
                           ref_abs_correlation=float(corr[-1]),level_ratio_db=float(20*np.log10(energy[chosen]/energy[-1])),
                           start_sample=lo,end_sample=hi))
    return result,None


def main():
    args=argparse.ArgumentParser()
    args.add_argument('cohort',choices=['dev/scores','test/scores_first_pair'])
    cohort=args.parse_args().cohort;split=cohort.split('/')[0]
    cfg=read(CFG);source=SEP/cohort/'summary.json';devices=read(source)['receipts']
    directory=OUT/cohort;directory.mkdir(parents=True,exist_ok=True)
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']==split}
    rows=[];excluded={};t=time.perf_counter()
    for key,h in sorted(devices.items()):
        run=SEP/split/key
        if digest(run/'complete.json')!=h:raise ValueError('Changed recording')
        sid,dev=key.split('/')
        rec=next(r for r in sessions[sid]['recordings'] if r['recording']==dev)
        data,reason=load_words(run,cfg,rec['audio_paths'][0])
        if reason:excluded[key]=reason
        rows.extend(dict(r,session=sid,recording=key) for r in data)
    elapsed=time.perf_counter()-t
    table=pd.DataFrame(rows)
    if table.empty or not table.excluded.isna().any():
        save(directory/'summary.json',dict(status='no eligible windows',excluded=excluded,source_sha256=digest(source)))
        return
    kept=table[table.excluded.isna()]
    x=kept[cfg['features']].to_numpy()
    y=kept.insertion.astype(int).to_numpy()
    fitfile=OUT/'dev/scores/model.json'
    if split=='dev':
        if np.unique(y).size<2:raise ValueError('Development has one class')
        scaler=StandardScaler().fit(x)
        lr=LogisticRegression(C=cfg['logistic_C'],random_state=cfg['seed']).fit(scaler.transform(x),y)
        save(fitfile,dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=lr.coef_[0].tolist(),
             intercept=float(lr.intercept_[0]),prevalence=float(y.mean()),meetings=sorted(kept.session.unique()),
             config_sha256=digest(CFG),source_sha256=digest(source),driver_sha256=digest(__file__)))
    fit=read(fitfile)
    if (fit['config_sha256']!=digest(CFG) or fit['driver_sha256']!=digest(__file__) or
        fit['source_sha256']!=digest(SEP/'dev/scores/summary.json')):raise ValueError('Changed development fit')
    if split=='test' and set(fit['meetings'])&set(sessions):raise ValueError('Overlapping fit/evaluation meetings')
    logits=((x-np.array(fit['mean']))/fit['scale'])@np.array(fit['coef'])+fit['intercept']
    prob=1/(1+np.exp(-np.clip(logits,-700,700)))
    table.loc[kept.index,'probability']=prob
    table.to_csv(directory/'words.csv.gz',index=False)
    calibration=[]
    bins=cfg['reliability_bins']
    for i in range(bins):
        mask=np.minimum((prob*bins).astype(int),bins-1)==i
        if mask.any():
            calibration.append(dict(bin=i,words=int(mask.sum()),estimated=prob[mask].mean(),observed=y[mask].mean()))
    flagged=prob>=cfg['decision_probability'];fp=int((flagged & (y==0)).sum());tp=int((flagged & (y==1)).sum())
    report=dict(status='measured',retained_words=len(table),scored_words=len(y),insertions=int(y.sum()),
        excluded_windows=table.excluded.dropna().value_counts().to_dict(),excluded_recordings=excluded,
        eligible_meetings=kept.session.nunique(),eligible_devices=kept.recording.nunique(),
        inference_feature_io_s=elapsed,fit_evaluation=(split=='dev'),source_sha256=digest(source),
        fit_sha256=digest(fitfile),tokens_sha256=digest(directory/'words.csv.gz'),
        AUROC=float(roc_auc_score(y,prob)) if np.unique(y).size==2 else None,
        average_precision=float(average_precision_score(y,prob)) if y.any() else None,
        Brier=float(brier_score_loss(y,prob)),constant_dev_Brier=float(np.mean((y-fit['prevalence'])**2)),
        flagged_insertions=tp,flagged_noninsertions=fp,calibration=calibration,scope=cfg['protocol'])
    fig,ax=plt.subplots(figsize=(3.5,3.05),layout='constrained')
    frame=pd.DataFrame(calibration)
    ax.plot([0,1],[0,1],lw=1,color='#888',ls='--',label='Perfect calibration')
    ax.plot(frame.estimated,frame.observed,color='#186579',marker='o',ms=4,label='Frozen dev. model')
    ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',xlabel='Estimated insertion probability',
           ylabel='Observed insertion fraction')
    ax.grid(alpha=.18);ax.legend(loc='upper left',fontsize=7,frameon=False)
    name='notsofar_word_acoustic_calibration_'+cohort.replace('/','_')
    caption=(f"Word-level insertion reliability in {cohort} for {len(y):,} normalized recognized tokens from "
             f"{kept.session.nunique()} eligible NOTSOFAR meeting(s) with multiple estimated streams. Points "
             "show populated fixed-width probability bins. The logistic model uses synchronized waveform "
             "correlations and relative level fitted on development recordings. The outcome is an alignment "
             "insertion under fixed speaker identities. The source table supplies bin counts; this figure "
             "cannot identify semantic hallucinations.")
    save_figure(fig,name,caption,frame)
    report['figure']=name
    save(directory/'summary.json',report)


if __name__=='__main__':
    main()
