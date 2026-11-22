"""Experiment A for every labeled recording on the four specified local corpora."""
from collections import Counter
import gzip
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from baselines.beyond_der.train import select_recording
from evaluation.intervals import by_speaker
from evaluation.io import digest, load_audio, read_jsonl
from evaluation.metrics import diarization
from evaluation.records import attach_prediction
from experiments.beyond_der_ami_analysis import nist_score
from scripts.serial_experiments import save


ROOT=Path('results/failure_analysis/local_census')
METRICS=Path('results/metrics')
MANIFEST=Path('results/manifests/sessions.jsonl')
CHECKPOINT=Path('checkpoints/beyond_der_local_baseline/averaged.pt')


def read(path):
    return json.loads(path.read_text())


def archived_predictions():
    predictions={}
    for dataset in ('notsofar','libricss'):
        folder=METRICS/'beyond_der_local/baseline'/dataset
        proof=read(folder/'completion.json'); path=folder/'predictions.jsonl'
        if digest(path)!=proof['predictions_sha256']:
            raise ValueError('Changed held-out predictions')
        for p in read_jsonl(path):
            predictions[dataset,p['session']]=dict(segments=p['segments'],first_stop=p['estimated_count'],
                recording=p['recording'],elapsed_s=p['runtime_seconds'],source=str(path),source_sha256=proof['predictions_sha256'])
    for path in (METRICS/'mcorec_development_diarization').glob('session_*/complete.json'):
        receipt=read(path); saved=path.parent/'predictions.json'
        if digest(saved)!=receipt['predictions_sha256']:
            raise ValueError('Changed MCoRec predictions')
        pred=read(saved)['baseline']
        predictions['mcorec',receipt['session']]=dict(segments=pred['segments'],first_stop=pred['first_stop'],
            elapsed_s=receipt['frontend_s']+pred['model_s'],source=str(saved),source_sha256=receipt['predictions_sha256'])
    if len(predictions)!=208:
        raise ValueError('Expected 183 held-out and 25 labeled development recordings')
    return predictions


def infer(model,frontend,recording):
    start=perf_counter()
    wave,rate=load_audio(recording)
    if rate!=frontend.sample_rate or wave.shape!=(recording['frames'],recording['channels']):
        raise ValueError('Native recording contract changed')
    x=features(wave,rate,frontend)
    with torch.inference_mode():
        prediction=model(x[None])
        count,segments=decode_segments(prediction,len(wave)/rate,frontend.frame_shift/1000,.5,.5)
    return dict(segments=segments,first_stop=count,recording=recording['recording'],elapsed_s=perf_counter()-start,
        audio_sha256={p:digest(p) for p in recording['audio_paths']})


def nist(session,segments):
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp); ref=work/'ref.rttm'; uem=work/'score.uem'
        speakers=by_speaker(session['utterances'],session['uem'])
        ref.write_text(''.join(f'SPEAKER input 1 {a:.9f} {b-a:.9f} <NA> <NA> {s} <NA> <NA>\n'
            for s,spans in speakers.items() for a,b in spans))
        uem.write_text(''.join(f'input 1 {a:.9f} {b:.9f}\n' for a,b in session['uem']))
        return nist_score('input',{'segments':segments},ref,uem,work)


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(2026);torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    model,frontend,ck=load_checkpoint(CHECKPOINT,'cpu')
    if len(ck['averaging'])!=10 or ck['training_settings']['objective']!='baseline':
        raise ValueError('Expected the frozen decoupled TA checkpoint')
    train=set(ck['training_provenance']['train_groups']); dev=set(ck['training_provenance']['dev_groups'])
    if train&dev:raise ValueError('Split membership overlap')
    protocol=dict(model=digest(CHECKPOINT),manifest=digest(MANIFEST),source=digest(__file__),thresholds=[.5,.5,.05],
        torch=str(torch.__version__),device_for_missing='cpu',seed=2026,threads=2,
        method='Locked local decoupled TA. Whole-recording inference; session-wide Hungarian alignment; zero collar; overlap included. Train and selection metrics are diagnostic. One selected recording per meeting.')
    lock=ROOT/'protocol.json'
    if lock.exists() and read(lock)!=protocol:raise ValueError('Changed census protocol')
    save(lock,protocol); protocol_hash=digest(lock)
    archived=archived_predictions()
    scores=[]; skipped=Counter()
    for s in read_jsonl(MANIFEST):
        dataset,session,split=s['dataset'],s['session'],s['split']
        if dataset not in ('notsofar','libricss','mcorec','wolf'):raise ValueError('Out-of-scope dataset')
        if not s['utterances'] or not s.get('uem'):
            skipped[dataset,split]+=1;continue
        role=('fit' if s['leakage_group'] in train else 'selection' if s['leakage_group'] in dev
              else 'heldout' if split=='test' else 'development')
        if (split=='train')!=(role=='fit') or (split=='test' and role!='heldout'):
            raise ValueError('Leakage or split mismatch')
        folder=ROOT/dataset/split/session;folder.mkdir(parents=True,exist_ok=True)
        receipt=folder/'complete.json'
        if not receipt.is_file():
            recording=select_recording(s)
            pred=archived.get((dataset,session))
            if pred is None:
                pred=infer(model,frontend,recording); raw=folder/'prediction.json';save(raw,pred)
                origin={'source':str(raw),'source_sha256':digest(raw),'reuse':False}
            else:
                if pred.get('recording',recording['recording'])!=recording['recording']:
                    raise ValueError('Different selected recording')
                origin={'source':pred['source'],'source_sha256':pred['source_sha256'],'reuse':True}
            score=diarization(s['utterances'],pred['segments'],s['uem'])
            independent=nist(s,pred['segments'])
            if max(abs(score[k]-v) for k,v in independent.items())>.005001:raise ValueError('NIST speaker-time mismatch')
            rows=attach_prediction(s,recording['recording'],'beyond_der_local_baseline',pred['segments'],score)
            if len({r['utterance_id'] for r in rows})!=len(rows):raise ValueError('Duplicate utterance')
            table=folder/'turns.jsonl.gz';temp=table.with_suffix('.part')
            with gzip.open(temp,'wt') as stream:
                for r in rows:
                    r.update(runtime=pred['elapsed_s'],runtime_scope='whole recording, non-additive',channel_subset=list(range(recording['channels'])),analysis_role=role)
                    stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
            temp.replace(table)
            save(receipt,dict(dataset=dataset,session=session,split=split,role=role,group=s['leakage_group'],recording=recording['recording'],
                reference_count=score['reference_count'],first_stop=pred['first_stop'],turns=len(rows),excluded_turns=len(s['utterances'])-len(rows),
                JER=score['JER'],DER=score['DER'],elapsed_s=pred['elapsed_s'],table_sha256=digest(table),protocol_sha256=protocol_hash,**independent,**origin))
        row=read(receipt)
        if row['protocol_sha256']!=protocol_hash or row['table_sha256']!=digest(folder/'turns.jsonl.gz'):
            raise ValueError('Changed census evidence')
        scores.append(row)
        if len(scores)%10==0:print('verified recordings',len(scores),dataset,split,session,flush=True)
    if len(scores)!=378 or skipped!=Counter({('mcorec','test'):67,('wolf','unassigned'):14}):
        raise ValueError('Incomplete local session census')
    frame=pd.DataFrame(scores)
    path=ROOT/'recordings.csv';frame.to_csv(path,index=False)
    save(ROOT/'summary.json',dict(recordings=len(scores),turns=int(frame.turns.sum()),excluded_outside_UEM=int(frame.excluded_turns.sum()),
        reused=int(frame.reuse.sum()),new_inference=int((~frame.reuse).sum()),skipped=[dict(dataset=k[0],split=k[1],recordings=v) for k,v in skipped.items()],
        by_split=frame.groupby(['dataset','split','role']).agg(recordings=('session','count'),turns=('turns','sum')).reset_index().to_dict('records'),
        protocol_sha256=digest(lock),recordings_sha256=digest(path)))
    print('complete',len(scores),flush=True)


if __name__=='__main__':
    main()
