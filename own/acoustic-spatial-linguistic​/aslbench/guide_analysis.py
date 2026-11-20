"""Remaining A2 slices from saved hypotheses; no model inference or test tuning."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from .common import dump,load_manifest,safe_id,progress


def time_slices(ref,hyp,duration,mapping):
    points=sorted({0.,duration}|{max(0.,min(duration,float(s[k]))) for s in ref+hyp for k in ['start','end']})
    mids=(np.array(points[:-1])+np.array(points[1:]))/2;dt=np.diff(points)
    rs=sorted({s['speaker'] for s in ref});hs=sorted({s['speaker'] for s in hyp})
    r=np.zeros((len(rs),len(mids)),bool);h=np.zeros((len(hs),len(mids)),bool)
    for s in ref:r[rs.index(s['speaker'])]|=(mids>=s['start'])&(mids<s['end'])
    for s in hyp:h[hs.index(s['speaker'])]|=(mids>=s['start'])&(mids<s['end'])
    correct=np.zeros_like(r)
    for hid,rid in mapping.items():
        if hid in hs and rid in rs:correct[rs.index(rid)] |= r[rs.index(rid)]&h[hs.index(hid)]
    nr=r.sum(0);nh=h.sum(0);nc=correct.sum(0)
    rows=[]
    for k in sorted(set(nr)):
        active=nr==k;seconds=float(dt[active].sum());den=float((nr[active]*dt[active]).sum())
        miss=float((np.maximum(nr-nh,0)[active]*dt[active]).sum())
        fa=float((np.maximum(nh-nr,0)[active]*dt[active]).sum())
        confusion=float(((np.minimum(nr,nh)-nc)[active]*dt[active]).sum())
        rows.append(dict(slice='instantaneous_active_speakers',value=str(k),time_seconds=seconds,
            reference_speaker_seconds=den,miss_seconds=miss,false_alarm_seconds=fa,confusion_seconds=confusion,
            der=(miss+fa+confusion)/den if den else None))
    bounds=[0,.5,1,2,4,8,float('inf')]
    for lower,upper in zip(bounds[:-1],bounds[1:]):
        selected=np.zeros_like(r)
        for s in ref:
            if lower<s['end']-s['start']<=upper:selected[rs.index(s['speaker'])]|=(mids>=s['start'])&(mids<s['end'])
        den=float((selected*dt).sum());hits=float(((selected&correct)*dt).sum())
        if den:rows.append(dict(slice='reference_utterance_duration',value=f'({lower},{upper}]',reference_speaker_seconds=den,
            correctly_attributed_seconds=hits,attribution_recall=hits/den,
            note='Speaker-time recall using the unchanged full-recording permutation; not a slice-specific remapped DER; duration bins may overlap in time'))
    return rows


def run(args):
    prior=Path(args.prior);out=Path(args.output);out.mkdir(parents=True,exist_ok=True);rows=[];recordings=[]
    dump(out/'protocol.json',dict(source='Immutable saved hypotheses from recovery_20261116',
        instantaneous_K='Exact joint reference/hypothesis endpoint integration; original whole-recording mapping frozen',
        duration_bins_seconds=[.5,1,2,4,8],duration_metric='Correctly attributed reference speaker-time recall, includes overlap',
        imbalance='Largest reference speaker word share; device-level metrics retain meeting cluster IDs',
        test_tuning=False,scope='Both NOTSOFAR releases, ECAPA and Community-1 known/unknown, four-slot SortFormer'))
    for split in ['dev','test']:
        for record in load_manifest('notsofar',split):
            for model,folder in [('ECAPA','notsofar'),('Community1','community'),('SortFormer','sortformer')]:
                path=prior/f'{folder}_{split}'/safe_id(record['id']);result=json.loads((path/'result.json').read_text());hyp=json.loads((path/'hypotheses.json').read_text())
                metrics=result['metrics'] if model!='SortFormer' else {'fixed_4_slots':result['metrics']}
                hypotheses=hyp['diarization'] if model!='SortFormer' else {'fixed_4_slots':hyp['diarization']}
                for count,m in metrics.items():
                    base=dict(split=split,model=model,count=count,session=record['id'],meeting=result['cluster'])
                    rows.extend(dict(base,**r) for r in time_slices(record['segments'],hypotheses[count],result['audio_seconds'],m['mapping']))
                    words=[s['n_words'] for s in m.get('per_speaker_cpwer',[])];total=sum(words)
                    recordings.append(dict(base,der=m['der'],jer=m['jer'],cpwer=m['cpwer']['error_rate'],
                        reference_speakers=m['n_reference_speakers'],overlap_speech_fraction=m['O_speech'],
                        largest_speaker_word_share=max(words)/total if total else None,
                        capacity_exceeded=model=='SortFormer' and m['n_reference_speakers']>4))
            progress('A2_slices',split=split,session=record['id'])
    for name,data in [('time_slices',rows),('recording_slices',recordings)]:
        keys=list(dict.fromkeys(k for r in data for k in r))
        with (out/(name+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(data)
    groups=defaultdict(list)
    for r in rows:groups[(r['split'],r['model'],r['count'],r['slice'],r['value'])].append(r)
    summary=[]
    for key,rr in groups.items():
        den=sum(r['reference_speaker_seconds'] for r in rr);item=dict(zip(['split','model','count','slice','value'],key))
        item.update(recordings=len(rr),meeting_clusters=len({r['meeting'] for r in rr}),reference_speaker_seconds=den)
        if key[3]=='instantaneous_active_speakers':
            err=sum(r['miss_seconds']+r['false_alarm_seconds']+r['confusion_seconds'] for r in rr)
            item.update(der=err/den if den else None,false_alarm_seconds=sum(r['false_alarm_seconds'] for r in rr))
        else:item['attribution_recall']=sum(r['correctly_attributed_seconds'] for r in rr)/den if den else None
        summary.append(item)
    dump(out/'summary.json',dict(time_slices=summary,recording_conditions=len(recordings),time_slice_rows=len(rows)))
    if len(recordings)!=515*5:raise RuntimeError('Incomplete A2 slice coverage')
    dump(out/'completion.json',dict(status='completed',recording_conditions=len(recordings),expected=2575))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);p.add_argument('--output',required=True);run(p.parse_args())
