"""Evaluate the frozen acoustic insertion model when a competing stream is silent."""
import argparse
import gzip
from collections import Counter

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import average_precision_score,brier_score_loss,roc_auc_score

from evaluation.io import digest, read_jsonl
from experiments.notsofar_word_consistency import CFG, KEYS, OUT, SEP, read
from scripts.serial_experiments import save


def features(signals, selected):
    energy=np.linalg.norm(signals,axis=1)
    other=(energy[:-1]>0)
    other[selected]=False
    if energy[selected]==0:return None,'selected stream silent'
    if energy[-1]==0:return None,'raw microphone silent'
    if not other.any():return None,'all competing streams silent'
    chosen=signals[selected]/energy[selected]
    x=signals[:-1][other]@chosen/energy[:-1][other]
    return (np.abs(x).max(),abs(signals[-1]@chosen/energy[-1]),20*np.log10(energy[selected]/energy[-1])),None


def main():
    p=argparse.ArgumentParser();p.add_argument('cohort',choices=['dev/scores','test/scores_first_pair'])
    cohort=p.parse_args().cohort;split=cohort.split('/')[0]
    folder=OUT/cohort;parent=read(folder/'summary.json');fitfile=OUT/'dev/scores/model.json';fit=read(fitfile);cfg=read(CFG)
    if digest(fitfile)!=parent['fit_sha256'] or fit['config_sha256']!=digest(CFG):raise ValueError('Changed frozen predictor')
    table=pd.read_csv(folder/'words.csv.gz',dtype={'speaker':str,'words':str},keep_default_na=False,float_precision='round_trip')
    events=read_jsonl('results/manifests/sessions.jsonl')
    events={s['session']:s for s in events if s['dataset']=='notsofar' and s['split']==split}
    flags={r:0 for r in ['selected stream silent','raw microphone silent','all competing streams silent']}
    report_rows=[];unchanged=0
    for key,rows in table.groupby('recording',sort=False):
        run=SEP/split/key;info=read(run/'complete.json')
        sid,dev=key.split('/');re=next(r for r in events[sid]['recordings'] if r['recording']==dev)
        streams=read(run/'streams.json')['streams'];signals=[];lookup={}
        for s in streams:
            f=run/f"speaker_slot_{s['slot']}.wav"
            if digest(f)!=s['waveform_sha256']:raise ValueError('Changed original score waveform')
            y,sr=sf.read(f,dtype='float32');lookup[s['estimated_identity']]=len(signals);signals.append(y)
        f=re['audio_paths'][0]
        if digest(f)!=info['ordered_audio_sha256'][0]:raise ValueError('Changed microphone')
        raw,rate=sf.read(f,dtype='float32');signals.append(raw)
        if rate!=sr or sr!=16000 or any(y.shape!=raw.shape for y in signals):raise ValueError('Clock mismatch')
        def identity(r):
            return tuple(r[k] for k in KEYS)
        # CSV round-trip preserves the exact binary timestamp values of the native JSON.
        inserted=Counter(identity(w) for w in read_jsonl(run/'unmatched_words.jsonl') if w['action']=='enhanced')
        records=rows.to_dict('records');all_keys=Counter(map(identity,records))
        if any(n>all_keys[k] for k,n in inserted.items()):raise ValueError('Unexpected token identity')
        for w in records:
            k=identity(w)
            if 0<inserted[k]<all_keys[k]:
                report_rows.append(dict(recording=key,**dict(zip(KEYS,k)),excluded='ambiguous identical token timestamps'));continue
            a,b=np.rint(np.array([w['start_time'],w['end_time']])*sr).astype(int)
            width=min(len(raw),max(round(cfg['minimum_window_s']*sr),b-a));center=(a+b)//2
            start=max(0,min(len(raw)-width,center-width//2))
            block=np.stack([s[start:start+width] for s in signals]).astype(np.float64)
            block-=block.mean(axis=1,keepdims=True)
            values,reason=features(block,lookup[w['speaker']])
            out=dict(recording=key,**dict(zip(KEYS,k)),excluded=reason,insertion=int(inserted[k]>0))
            if reason:
                flags[reason]+=1
            else:
                logits=((np.array(values)-fit['mean'])/fit['scale'])@np.array(fit['coef'])+fit['intercept']
                prob=1/(1+np.exp(-np.clip(logits,-700,700)))
                if not w['excluded']:
                    if abs(prob-float(w['probability']))>1e-9:raise ValueError('Different predictor on an original eligible word')
                    unchanged+=1
                out.update(dict(zip(cfg['features'],values)),probability=prob)
            report_rows.append(out)
    all_words=pd.DataFrame(report_rows);valid=all_words[all_words.excluded.isna()];y=valid.insertion.astype(int);prob=valid.probability
    if unchanged!=parent['scored_words'] or len(all_words)!=parent['retained_words']:raise ValueError('Lost original token')
    flagged=prob>=cfg['decision_probability'];save_path=folder/'available_streams.csv.gz'
    all_words.to_csv(save_path,index=False)
    save(folder/'available_streams.json',dict(scored_words=len(valid),retained_words=len(all_words),insertions=int(y.sum()),
        original_policy_words_unchanged=unchanged,exclusions=flags,ambiguous=int(all_words.excluded.eq('ambiguous identical token timestamps').sum()),
        Brier=float(brier_score_loss(y,prob)),constant_dev_Brier=float(np.mean((y-fit['prevalence'])**2)),
        AUROC=float(roc_auc_score(y,prob)) if y.nunique()==2 else None,average_precision=float(average_precision_score(y,prob)) if y.any() else None,
        flagged_insertions=int(((y==1)&flagged).sum()),flagged_noninsertions=int(((y==0)&flagged).sum()),device_count=valid.recording.nunique(),
        meeting_count=valid.recording.str.split('/').str[0].nunique(),parent_sha256=digest(folder/'summary.json'),fit_sha256=digest(fitfile),
        table_sha256=digest(save_path),driver_sha256=digest(__file__),scope='Post-hoc eligibility sensitivity. Retain the exact development coefficients. Correlations require the selected stream, the raw microphone and at least one non-silent competing output. All previously eligible probabilities must replay unchanged.'))


if __name__=='__main__':
    main()
