"""Measure damage and recovery after complete session adaptation while retaining speaker slots."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluation.io import digest, read_jsonl
from evaluation.records import attach_prediction
from scripts.serial_experiments import save

ROOT=Path('results/metrics/mca_five_epoch_local_teacher')


def read(p):
    return json.loads(p.read_text())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],required=True);ap.add_argument('--first',action='store_true');a=ap.parse_args()
    base=ROOT/a.split;src=base/('first.json' if a.first else 'summary.json');inputs=read(src)
    out=base/('failure_first' if a.first else 'failure_all');out.mkdir(exist_ok=True)
    data={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss' and s['split']==a.split}
    turns=[];prices=[];seen=set()
    for path in sorted(base.glob('*/complete.json')):
        p=read(path);sid=p['session']
        if sid not in inputs['receipts']:continue
        if sid in seen or digest(path)!=inputs['receipts'][sid]:raise ValueError('Adapted recording identity mismatch')
        seen.add(sid);m=p['metrics'];where=path.parent;s=data[sid]
        if digest(where/'per_turn.jsonl.gz')!=p['files']['per_turn.jsonl.gz']:raise ValueError('Changed native before/after')
        with gzip.open(where/'per_turn.jsonl.gz','rt') as f:
            native=pd.DataFrame([{'id':r['utterance_id'],'which':r['baseline_prediction'],'recall':r['mapped_activity_recall']} for r in map(json.loads,f)]).pivot(index='id',columns='which',values='recall')
        pred=read(where/'prediction.json')
        fixed=dict(m['after'],mapping=m['before']['mapping'])
        recs=attach_prediction(s,pred['recording'],'after_fixed_identity',pred['segments'],fixed)
        for r in recs:
            h=native.loc[r['utterance_id']]
            r.update(before_recall=h.before,after_rematched_recall=h.after,recovery_success=bool(h.before<.05 and r['mapped_activity_recall']>=.5),
                previously_covered_damaged=bool(h.before>=.5 and r['mapped_activity_recall']<.5),recovery_action='five_epoch_local_teacher_KD',identity_scope='Initial per-session reference mapping applied to persistent native enrollment slots')
            turns.append(r)
        epochs=read(where/'training_epochs.json')
        if len(epochs)!=5 or sum(x['examples'] for x in epochs)!=p['total_training_windows']:raise ValueError('Incomplete local KD')
        audio=next(r['duration'] for r in s['recordings'] if r['recording']==pred['recording'])
        prices.append(dict(session=sid,parent=s['leakage_group'],examples=p['total_training_windows'],actual_training_s=sum(x['seconds'] for x in epochs),
            audio_s=audio,peak_gpu_bytes=max(x['peak_gpu_bytes'] for x in epochs),before_DER=m['before']['DER'],after_DER=m['after']['DER'],reference_s=m['after']['reference_speaker_seconds']))
    if seen!=set(inputs['receipts']):raise ValueError('Missing predicted session')
    ledger=out/'turns.jsonl.gz'
    with gzip.open(ledger,'wt') as f:
        for r in turns:f.write(json.dumps(r,allow_nan=False)+'\n')
    df=pd.DataFrame(turns);cs=pd.DataFrame(prices);cs.to_csv(out/'training_cost.csv',index=False)
    source=cs.reference_s.sum()
    save(out/'summary.json',dict(recordings=len(cs),parents=cs.parent.nunique(),turns=len(df),initial_misses=int(df.before_recall.lt(.05).sum()),
        recovered=int(df.recovery_success.sum()),rematched_recovered=int((df.before_recall.lt(.05)&df.after_rematched_recall.ge(.5)).sum()),
        covered_before=int(df.before_recall.ge(.5).sum()),damaged=int(df.previously_covered_damaged.sum()),
        before_DER=float(np.dot(cs.before_DER,cs.reference_s)/source),after_DER=float(np.dot(cs.after_DER,cs.reference_s)/source),
        training_examples=int(cs.examples.sum()),training_s=cs.actual_training_s.sum(),training_only_RTF=cs.actual_training_s.sum()/cs.audio_s.sum(),peak_gpu_bytes=int(cs.peak_gpu_bytes.max()),
        turns_sha256=digest(ledger),cost_sha256=digest(out/'training_cost.csv'),inputs_sha256=digest(src),code_sha256=digest(__file__),
        scope='Five-epoch recording-specific BCE plus published KD expression with a locally trained teacher. UTC duration includes native training steps. For the first development recording epoch 5 briefly overlapped an independent GPU count probe. Training-only timing excludes source construction, ASR, model initialization and scoring. Whole-recording transductive adaptation.'))


if __name__=='__main__':main()
