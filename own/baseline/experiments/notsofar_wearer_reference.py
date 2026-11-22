"""Measure acoustic association to independent close-talk microphones on matched native ASR outputs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import correlate, resample_poly

from evaluation.io import digest, read_jsonl
from experiments.figures import plt, save as save_figure
from experiments.notsofar_word_consistency import KEYS, NORMALIZE, SEP
from scripts.notsofar_close_talk_sources import COHORTS, ROOT as SOURCE
from scripts.serial_experiments import save

M = Path('results/metrics')
OUT = Path('results/failure_analysis/notsofar_wearer_reference')
CFG = Path('configs/notsofar_wearer_reference.json')


def read(path):
    return json.loads(path.read_text())


def peak_correlations(query, reference):
    """Per-microphone maximum absolute Pearson correlation over valid contiguous windows."""
    q = np.asarray(query,dtype=float)
    q = q-q.mean()
    energy = q @ q
    if energy <= 0 or reference.shape[1] < len(q):
        return np.full(len(reference),np.nan)
    peaks=[]
    for track in reference:
        v=track.astype(np.float64)
        sums=np.r_[0.,np.cumsum(v)]
        squares=np.r_[0.,np.cumsum(v*v)]
        n=len(q)
        power=np.maximum(0.,squares[n:]-squares[:-n]-(sums[n:]-sums[:-n])**2/n)
        valid=power>max(float(power.max())*1e-12,1e-18)
        if valid.any():
            cross=correlate(v,q,mode='valid',method='fft')[valid]
            peaks.append(min(1.,float(np.max(np.abs(cross)/np.sqrt(energy*power[valid])))))
        else:
            peaks.append(np.nan)
    return np.array(peaks)


def waveform(path,sha,rate):
    if digest(path)!=sha:raise ValueError('Original waveform changed')
    samples,sr=sf.read(path,dtype='float32')
    if samples.ndim!=1 or sr%rate:raise ValueError('Incompatible source grid')
    return resample_poly(samples,1,sr//rate)


def measure(key,session,cohort,roster,registered,cfg):
    split=cohort.split('/')[0];sid,dev=key.split('/')
    run=SEP/split/key
    proof=read(run/'complete.json')
    if not proof['retained_audio']:raise ValueError('Native audio not retained')
    mapping_file=M/'notsofar_challenge_sc_nsd'/split/key/'metrics.json'
    mapping=read(mapping_file)['SC_initialized_NSD']['mapping']
    rec=next(r for r in session['recordings'] if r['recording']==dev)
    rate=cfg['analysis_hz']
    raw=waveform(rec['audio_paths'][0],proof['ordered_audio_sha256'][0],rate)
    streams=read(run/'streams.json')['streams']
    audio={r['estimated_identity']:waveform(run/f"speaker_slot_{r['slot']}.wav",r['waveform_sha256'],rate) for r in streams}
    names=sorted(roster.speaker.unique())
    reference=[]
    for speaker in names:
        paths=roster.loc[roster.speaker.eq(speaker),'file'].unique()
        if len(paths)!=1:raise ValueError('Ambiguous wearer mapping')
        rel=paths[0]
        reference.append(waveform(SOURCE/rel,registered[rel]['sha256'],rate))
    if len({len(a) for a in reference})!=1:raise ValueError('Unaligned wearer tracks')
    ref=np.stack(reference)
    key_of=lambda w:tuple(w[k] for k in KEYS)
    insertions=Counter(key_of(v) for v in read_jsonl(run/'unmatched_words.jsonl') if v['action']=='enhanced')
    words=[dict(words=t,speaker=w['speaker'],start_time=w['start'],end_time=w['end']) for w in read_jsonl(run/'words.jsonl') for t in NORMALIZE(w['word']).split()]
    total=Counter(map(key_of,words))
    if any(total[k]<n for k,n in insertions.items()):raise ValueError('Unaligned insertion ledger')
    rows=[]
    lag=round(cfg['lag_s']*rate);offset=round(cfg['displaced_control_s']*rate)
    for w in words:
        k=key_of(w);sid_est=w['speaker'];mapped=mapping.get(sid_est)
        row=dict(recording=key,**w,wearer=mapped,insertion=bool(insertions[k]),exclusion=None)
        rows.append(row)
        if 0<insertions[k]<total[k]:
            row['exclusion']='ambiguous identical token timestamps';continue
        if mapped not in names:
            row['exclusion']='unmapped wearer';continue
        mid=(w['start_time']+w['end_time'])/2
        active=roster[(roster.start<=mid)&(mid<roster.end)].speaker.unique()
        row['wearer_sole_annotated']=len(active)==1 and active[0]==mapped
        row['active_reference_speakers']=len(active)
        n=round(rate*np.clip(w['end_time']-w['start_time'],cfg['minimum_window_s'],cfg['maximum_window_s']))
        start=round(mid*rate)-n//2;end=start+n
        if start-lag<0 or end+lag>min(len(raw),ref.shape[1],len(audio[sid_est])):
            row['exclusion']='incomplete reference window';continue
        idx=names.index(mapped)
        for label,signal in [('enhanced',audio[sid_est]),('raw',raw)]:
            q=signal[start:end]
            peaks=peak_correlations(q,ref[:,start-lag:end+lag])
            if np.isfinite(peaks).all():
                row[label+'_wearer']=peaks[idx]
                row[label+'_strongest_other']=np.delete(peaks,idx).max()
            if end+offset+lag<=ref.shape[1]:
                row[label+'_displaced']=peak_correlations(q,ref[idx:idx+1,start+offset-lag:end+offset+lag])[0]
        if not all(np.isfinite(row.get(c,np.nan)) for c in ['enhanced_wearer','raw_wearer','enhanced_strongest_other','raw_strongest_other']):
            row['exclusion']='silence or undefined correlation'
    return rows,digest(mapping_file)


def main():
    p=argparse.ArgumentParser();p.add_argument('cohort',choices=COHORTS);cohort=p.parse_args().cohort
    cfg=read(CFG);parent=SEP/cohort/'summary.json';matched=SOURCE/'matched_audio.json';source=read(matched)
    turns=SOURCE/'speaker_turns.csv.gz'
    if digest(turns)!=source['roster_sha256']:raise ValueError('Wearer roster changed')
    roster=pd.read_csv(turns)
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']==cohort.split('/')[0]}
    rows=[];checks={}
    for key,sha in read(parent)['receipts'].items():
        if digest(SEP/cohort.split('/')[0]/key/'complete.json')!=sha:raise ValueError('Changed recognition result')
        sid=key.split('/')[0];part,proof=measure(key,sessions[sid],cohort,roster[roster.meeting.eq(sid)],source['files'],cfg)
        rows.extend(part);checks[key]=proof
    target=OUT/cohort;target.mkdir(exist_ok=True,parents=True)
    table=pd.DataFrame(rows);table.to_csv(target/'words.csv.gz',index=False)
    eligible=table[table.exclusion.isna()]
    groups=[]
    for (recording,insertion),g in eligible.groupby(['recording','insertion']):
        for label in ['raw','enhanced']:
            score=g[label+'_wearer'];other=g[label+'_strongest_other'];shifted=g[label+'_displaced']
            groups.append(dict(recording=recording,insertion=bool(insertion),input=label,tokens=len(g),
                median_own=float(score.median()),median_other=float(other.median()),median_displaced=float(shifted.median()),
                own_above_all_other=int((score>other).sum()),paired_displaced=int(shifted.notna().sum()),
                sole_wearer_tokens=int(g.wearer_sole_annotated.sum())))
    group=pd.DataFrame(groups)
    name='notsofar_personal_microphone_'+cohort.replace('/','_')
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.85),sharey=True,layout='constrained')
    for ax,label,title in zip(axes,['raw','enhanced'],['Raw reference channel','Beamformed speaker stream'],strict=True):
        g=group[group.input.eq(label)]
        for i,(rec,z) in enumerate(g.groupby('recording',sort=True)):
            for insertion,color,mark in [(False,'#246b76','o'),(True,'#a95436','D')]:
                r=z[z.insertion.eq(insertion)]
                if r.empty:continue
                dx=(i-(g.recording.nunique()-1)/2)*.055
                ax.plot(np.arange(3)+dx,r[['median_own','median_other','median_displaced']].iloc[0],marker=mark,
                        color=color,ls='-' if i%2==0 else '--',lw=1,ms=4,
                        label=('Extra word' if insertion else 'Other decoded word') if i==0 else None)
        ax.set(xticks=[0,1,2],xticklabels=['Assigned\nwearer','Strongest\nother','Wearer\n+2 seconds'],title=title,ylim=(0,1))
        ax.grid(axis='y',alpha=.20)
    axes[0].set_ylabel('Median peak |correlation|')
    axes[1].legend(frameon=False,loc='upper right',fontsize=7)
    save_figure(fig,name,'Post-scoring physical microphone comparison on '+cohort+'. Lines connect medians from each original device, grouped by fixed-identity word alignment. Other decoded words include substitutions. Each word uses the same timestamp in the separated stream and raw microphone. The displaced reference is a timing control. Wearer microphones can contain other voices. The assigned wearer uses the reference identity mapping. The unit is a word/device instance.',group)
    save(target/'summary.json',dict(cohort=cohort,records=len(table),eligible=len(eligible),meetings=len({r.split('/')[0] for r in checks}),
        exclusions={str(k):int(v) for k,v in table.exclusion.dropna().value_counts().items()},groups=groups,figure=name,
        table_sha256=digest(target/'words.csv.gz'),native_sha256=digest(parent),wearer_sources_sha256=digest(matched),
        mapping_sha256=checks,config_sha256=digest(CFG),analysis_sha256=digest(__file__)))
    print(len(table),len(eligible),name,flush=True)


if __name__=='__main__':
    main()
