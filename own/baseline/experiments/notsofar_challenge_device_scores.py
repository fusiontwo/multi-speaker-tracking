"""Pair the two original challenge devices using one transcript and one sampling unit per meeting."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluation.io import digest
from experiments.figures import plt,save as figure
from scripts.notsofar_challenge_roster import OUT
from scripts.serial_experiments import save

def main():
    receipt=json.loads((OUT/'diarization_complete.json').read_text())
    rows=[];pairs=[];source_frames={}
    for key,expected in sorted(receipt['devices'].items()):
        dst=OUT/'predictions'/key
        if digest(dst/'complete.json')!=expected:raise ValueError('Invalid device receipt')
        seal=json.loads((dst/'complete.json').read_text())
        if any(digest(dst/k)!=v for k,v in seal['files'].items()):raise ValueError('Changed native output')
        sid,device=key.split('/')
        family='Plaza' if device=='mc_plaza_0' else 'Rockfall'
        for name,m in json.loads((dst/'metrics.json').read_text()).items():
            rows.append(dict(session=sid,device=device,family=family,profile=name,
                **{k:m[k] for k in ('miss_seconds','false_alarm_seconds','confusion_seconds','reference_speaker_seconds','JER','reference_count','first_stop_count','model_decode_seconds','shared_features_seconds','audio_seconds','max_nist_difference_s')},
                first_stop_abs_error=abs(m['first_stop_count']-m['reference_count'])))
        columns=['session','utterance_id','ground_truth_speaker','baseline_prediction','mapped_activity_recall','overlap_ratio','speaker_total_speaking_duration']
        with gzip.open(dst/'utterances.jsonl.gz','rt') as f:
            df=pd.DataFrame.from_records(({k:r[k] for k in columns} for r in map(json.loads,f)))
        source_frames.setdefault(sid,{})[family]=df
        if len(source_frames[sid])==2:
            a,b=(source_frames[sid][k] for k in ('Plaza','Rockfall'))
            cols=[k for k in columns if k!='mapped_activity_recall']
            pair=a.merge(b,on=cols,suffixes=('_plaza','_rockfall'),validate='one_to_one')
            if len(pair)!=len(a) or len(a)!=len(b):raise ValueError('Mismatched reference turns or condition clock')
            pairs.append(pair);del source_frames[sid]
    table=pd.DataFrame(rows)
    if len(table)!=640 or len(pairs)!=80 or source_frames:raise ValueError('Incomplete original MC track')
    combined=pd.concat(pairs,ignore_index=True)
    native=OUT/'device_metrics.csv';table.to_csv(native,index=False)
    turns=OUT/'paired_activity.csv.gz'
    combined.to_csv(turns,index=False,compression={'method':'gzip','mtime':0})
    cluster={}
    rates=[]
    for name,g in table.groupby('profile'):
        scores={}
        for family,dev in g.groupby('family'):
            dev=dev.sort_values('session')
            data=dev[['miss_seconds','false_alarm_seconds','confusion_seconds','reference_speaker_seconds']].to_numpy()
            draws=np.random.default_rng(2026).integers(0,len(data),(2000,len(data)))
            pooled=data.sum(0);bs=data[draws].sum(1)
            scores[family]=(pooled[:3].sum()/pooled[3],bs[:,:3].sum(1)/bs[:,3])
            rates.append(dict(profile=name,family=family,meetings=len(dev),DER=scores[family][0],
                DER_CI95=np.quantile(scores[family][1],[.025,.975]).tolist(),MI=pooled[0]/pooled[3],FA=pooled[1]/pooled[3],CF=pooled[2]/pooled[3],
                mean_meeting_JER=dev.JER.mean(),first_stop_MAE=dev.first_stop_abs_error.mean()))
        diff=scores['Rockfall'][0]-scores['Plaza'][0]
        ci=np.quantile(scores['Rockfall'][1]-scores['Plaza'][1],[.025,.975]).tolist()
        qry=combined[combined.baseline_prediction.eq(name)]
        a=qry.mapped_activity_recall_plaza;b=qry.mapped_activity_recall_rockfall
        cluster[name]=dict(utterances=len(qry),plaza_missed=int(a.lt(.05).sum()),rockfall_missed=int(b.lt(.05).sum()),
            plaza_missed_rockfall_covered=int((a.lt(.05)&b.ge(.50)).sum()),plaza_covered_rockfall_missed=int((a.ge(.50)&b.lt(.05)).sum()),
            plaza_covered_rockfall_below_half=int((a.ge(.50)&b.lt(.50)).sum()),missed_both=int((a.lt(.05)&b.lt(.05)).sum()),
            rockfall_minus_plaza_DER=diff,paired_meeting_CI95=ci)
    labels={'baseline':'TA','hybrid_alpha1':'TA hybrid α=1','hybrid_alpha2':'TA hybrid α=2','eda_baseline':'EDA'}
    plot=pd.DataFrame([dict(profile=k,label=labels[k],**v) for k,v in cluster.items()])
    plot[['low','high']]=pd.DataFrame(plot.pop('paired_meeting_CI95').tolist(),index=plot.index)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.05,2.5),gridspec_kw={'width_ratios':[1,1.3]},layout='constrained')
    y=np.arange(len(plot))
    diff=100*plot.rockfall_minus_plaza_DER.to_numpy()
    ax.axvline(0,color='#697580',lw=.7)
    ax.hlines(y,100*plot.low,100*plot.high,color='#397583',lw=1.6);ax.scatter(diff,y,color='#234d5e',s=20)
    ax.set(yticks=y,yticklabels=plot.label,xlabel='Rockfall − Plaza DER (pp)',title='Paired device difference')
    bx.scatter(plot.plaza_missed_rockfall_covered,y-.11,s=24,color='#246d80',label='Only Rockfall covers')
    bx.scatter(plot.plaza_covered_rockfall_missed,y+.11,s=23,marker='D',facecolors='none',edgecolors='#a85b35',label='Only Plaza covers')
    bx.set(yticks=y,yticklabels=[],xlabel='Reference turns (count)',title='Miss on the other device')
    bx.legend(loc='best',fontsize=6.4)
    for axis in (ax,bx):axis.invert_yaxis();axis.grid(axis='x',alpha=.18)
    figure(fig,'notsofar_original_paired_devices','Four locally trained diarizers on both organizer-selected microphone arrays in all 80 CHiME-8 NOTSOFAR evaluation meetings. Left, Rockfall minus Plaza change in diarization error with paired 95% meeting-bootstrap intervals. Right, turns with less than 5% mapped activity recall on one device and at least 50% recall on the other. Each array supplies a seven-channel mean to the frozen mono frontend. The same physical speech and reference labels occur on both devices. The two Rockfall device identifiers vary by meeting. Coverage is evaluated after a separate session-level assignment per device.',plot)
    save(OUT/'summary.json',dict(meetings=80,devices=160,profile_device_conditions=len(table),profiles=rates,paired=cluster,
        nist_max_abs_s=float(table.max_nist_difference_s.max()),roster_sha256=receipt['roster_sha256'],
        per_device_sha256=digest(native),turns_sha256=digest(turns),evaluation_sha256=digest(OUT/'diarization_complete.json'),
        code_sha256=digest(__file__),scope='Local pretrained-without-80kh models, original challenge array/label identity, whole-recording arithmetic mean. Device differences may reflect placement, sensor and acoustics. Post-hoc permutation alignment. Activity recovery and damage; lexical ASR recovery unmeasured.'))

if __name__=='__main__':main()
