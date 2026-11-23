"""Rescore native intervals on a common event grid and join stable utterance keys."""
from collections import Counter
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from evaluation.datasets import build
from evaluation.io import digest, read_jsonl

OUT = Path('results/baseline_reanalysis')
METRICS = Path('results/metrics')
CENSUS = Path('results/failure_analysis/local_census')
QUAL = METRICS/'baseline_qualification/beyond_der'
NS = 10**9


def read(p):
    return json.loads(Path(p).read_text())


def ns(t):
    return round(float(t)*NS)


def intervals(rows):
    return [(ns(u['start']),ns(u['end']),str(u['speaker'])) for u in rows]


def mask(rows, edges):
    ids = sorted({name for a,b,name in rows if b>a})
    index = {s:i for i,s in enumerate(ids)}
    changes = np.zeros((len(edges),len(ids)),dtype=np.int32)
    for a,b,k in rows:
        if b>a:
            i,j = edges.searchsorted([a,b])
            changes[i,index[k]] += 1
            changes[j,index[k]] -= 1
    return ids, changes.cumsum(axis=0)[:-1]>0


def evaluate(s, pred, seal, path, count, threshold, checkpoint, model_name='Beyond DER TA'):
    ref = intervals(s['utterances'])
    hyp = intervals(pred)
    region = [(ns(a),ns(b),'score') for a,b in s['uem']]
    edges = np.unique([t for a,b,_ in ref+hyp+region for t in (a,b)])
    refids,r = mask(ref,edges)
    hypids,h = mask(hyp,edges)
    _,inside = mask(region,edges)
    dt = np.diff(edges)*inside[:,0]
    nr,nh = r.sum(1),h.sum(1)
    joint = (dt[:,None]*r).T@h.astype('int64')
    ri,hi = linear_sum_assignment(joint,maximize=True)
    assignment = {i:j for i,j in zip(ri,hi) if joint[i,j]>0}
    same = sum(joint[i,j] for i,j in assignment.items())
    numerators = np.array([dt@np.maximum(nr-nh,0),dt@np.maximum(nh-nr,0),
                           dt@np.minimum(nr,nh)-same])
    den = dt@nr
    totals = dt@r
    sid = s['session']
    group = dict(dataset=s['dataset'],split=s['split'],session=sid,group=s['leakage_group'],
                 recording=seal['recording'])
    seconds = seal['elapsed_s']
    common = dict(**group,baseline_model=model_name,checkpoint=checkpoint,
                  channel_subset='0',recovery_action=None,spatial_metadata=None,
                  runtime=seconds if threshold==.5 else None,runtime_scope='shared whole recording',
                  RTF=seconds/next(rec['duration'] for rec in s['recordings'] if rec['recording']==seal['recording']) if threshold==.5 else None,
                  FLOPs=None,WER=None,SI_SDR=None,recovery_success=None,damage=None,false_recovery=None,
                  first_stop=count,activity_threshold=threshold,prediction_source=str(path),
                  total_speakers=int(sum(totals>0)))
    score = dict(**group,total_speakers=common['total_speakers'],first_stop=count,active_slots=int(sum(dt@h>0)),
                 miss_s=numerators[0]/NS,fa_s=numerators[1]/NS,conf_s=numerators[2]/NS,
                 ref_s=den/NS,DER=numerators.sum()/den,threshold=threshold,source=str(path),
                 source_sha256=digest(path) if path.suffix!='.jsonl' else seal['source_sha256'])
    if threshold==.5 and 'DER' in seal:
        assert abs(score['DER']-seal['DER'])<1.e-5,(sid,score['DER'],seal['DER'])
    speakers = []
    turns = []
    last = {}
    for i,k in enumerate(refids):
        if totals[i]==0:
            continue
        j = assignment.get(i)
        recall = joint[i,j]/totals[i] if j is not None else 0.
        speakers.append(dict(**group,ground_truth_speaker=k,predicted_speaker=hypids[j] if j is not None else None,
                             seconds=totals[i]/NS,recall=recall,never=recall==0))
    by_id = {v['ground_truth_speaker']:v for v in speakers}
    for u in sorted(s['utterances'],key=lambda u:(u['start'],u['end'],u['speaker'])):
        k = str(u['speaker'])
        lo,hi = edges.searchsorted([ns(u['start']),ns(u['end'])])
        w = dt[lo:hi]
        d = w.sum()
        if not d:
            continue
        sl = slice(lo,hi)
        sp = by_id[k]
        j = assignment.get(refids.index(k))
        tracked = h[sl,j] if j is not None else np.zeros(len(w),dtype=bool)
        recall = w@tracked/d
        other = float((w@h[sl]).max(initial=0)/d)
        miss = recall<.05
        confusion = w@((~tracked)&(nh[sl]>=nr[sl]))/NS
        deficit = w@((~tracked)&(nr[sl]>1)&(nh[sl]<nr[sl]))/NS
        overlap = w@(nr[sl]>1)/NS
        # Can another single existing track cover at least half the turn with its timing unchanged?
        if not miss:
            actionability = 'mapped activity present'
        elif other>=.5:
            actionability = 'other slot covers half; identity oracle'
        elif w@(nh[sl]>0)>=.5*d:
            actionability = 'fragmented across slots; stitching needed'
        elif j is None:
            actionability = 'no session match; new identity and activity needed'
        else:
            actionability = 'known identity; more activity needed'
        turns.append(dict(**common,utterance_id=u['utterance_id'],ground_truth_speaker=k,
                     predicted_speaker=sp['predicted_speaker'],start=u['start'],end=u['end'],duration=u['duration'],
                     scored_duration=d/NS,speaker_total_duration=sp['seconds'],concurrent_speakers=int(nr[sl][w>0].max()),
                     overlap_duration=overlap,overlap_ratio=overlap/(d/NS),first_appearance=k not in last,
                     gap=None if k not in last else max(0,u['start']-last[k]),prediction=recall,
                     speaker_recall=sp['recall'],speaker_miss=sp['never'],utterance_miss=miss,
                     overlap_deficit_s=deficit,confusion_s=confusion,count_error=count-common['total_speakers'],
                     error_type='mapped activity <5%' if miss else 'partial coverage' if recall<.5 else 'covered',
                     actionability=actionability,DER=None,annotation_kind=u.get('annotation_kind','lexical')))
        last[k]=max(u['end'],last.get(k,0))
    # Time by distinct active reference speakers. Each UEM second is counted once.
    timeline=[]
    for a,b,n,valid in zip(edges[:-1],edges[1:],nr,inside[:,0]):
        if not valid:
            continue
        if timeline and timeline[-1]['end']==a/NS and timeline[-1]['concurrency']==n:
            timeline[-1]['end']=b/NS
        else:
            timeline.append(dict(**group,start=a/NS,end=b/NS,concurrency=int(n)))
    return score,speakers,turns,timeline


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir='/dev/shm') as scratch:
        sessions=build(scratch)
        for name in ('sessions.jsonl','issues.jsonl'):
            assert digest(Path(scratch)/name)==digest(Path('results/manifests_20261122')/name),name
        (OUT/'dataset_inventory.json').write_bytes((Path(scratch)/'summary.json').read_bytes())
    checkpoint = digest(Path('checkpoints/beyond_der_local_baseline/averaged.pt'))
    assert read(QUAL/'inference_profile.json')['checkpoint_sha256']==checkpoint
    recordings=[]; speakers=[]; timeline=[]; cache={}
    with gzip.open(OUT/'utterances.csv.gz','wt') as stream:
        for s in sessions:
            if not s['utterances'] or not s.get('uem'):
                continue
            ds,sid,split=s['dataset'],s['session'],s['split']
            seal=read(CENSUS/ds/split/sid/'complete.json')
            path=Path(seal['source'])
            thr=.5
            count=seal['first_stop']
            if ds=='notsofar' and split in ('test','dev'):
                path=QUAL/split/sid/'posterior.npz'
                with np.load(path) as posterior:
                    count=int(posterior['count'])
                    thr=read(QUAL/'inference_profile.json')['activity_threshold']
                    sig=posterior['probs'][:,:count]>thr
                    end=float(posterior['length'])
                segs=[]
                for j in range(count):
                    transitions=np.diff(np.pad(sig[:,j].astype('int8'),1))
                    for a,b in zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1),strict=True):
                        segs.append(dict(speaker=f'spk{j}',start=min(end,.01*a),end=min(end,.01*b)))
            elif path.suffix=='.jsonl':
                if path not in cache:
                    assert digest(path)==seal['source_sha256']
                    cache[path]={r['session']:r for r in read_jsonl(path)}
                segs=cache[path][sid]['segments']
            else:
                assert digest(path)==seal['source_sha256']
                p=read(path)
                segs=p.get('baseline',p)['segments']
            record,sp,turn,times=evaluate(s,segs,seal,path,count,thr,checkpoint)
            record['annotation_sha256']=s.get('annotation_sha256')
            assert len(turn)==seal['turns']
            pd.DataFrame(turn).to_csv(stream,index=False,header=not recordings)
            recordings.append(record);speakers.extend(sp);timeline.extend(times)
    assert len(recordings)==378
    for name,rows in [('recordings.csv',recordings),('speakers.csv',speakers),('concurrency.csv.gz',timeline)]:
        pd.DataFrame(rows).to_csv(OUT/name,index=False)


if __name__=='__main__':
    main()
