"""Add the frozen EEND-EDA to both original AMI inputs, paired with the prior EEND-TA runs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import soundfile as sf
import torch
from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.io import digest
from evaluation.metrics import diarization
from evaluation.records import attach_prediction
from experiments.beyond_der_ami import fetch_audio, OUT as TA, LOCAL
from experiments.beyond_der_ami_analysis import nist_score
from scripts.serial_experiments import save

ROOT=Path('results/metrics/beyond_der_ami_eda')
CK=Path('checkpoints/beyond_der_local_eda_baseline/averaged.pt')
EDA_CFG=Path('configs/beyond_der_eda_evaluation.json')


def read(path):
    return json.loads(path.read_text())


def score_one(sid, ch, model, frontend, config, client, weight_sha):
    target=ROOT/sid/ch
    target.mkdir(exist_ok=True,parents=True)
    old=TA/sid/ch
    parent=read(old/'complete.json')
    source=dict(ta_receipt=digest(old/'complete.json'),checkpoint=weight_sha,driver=digest(__file__),
                model=digest('baselines/beyond_der/model.py'),config=digest(EDA_CFG))
    rec=target/'complete.json'
    if rec.exists():
        s=read(rec)
        if s['inputs']!=source or any(digest(target/f)!=v for f,v in s['files'].items()):raise ValueError('Changed EDA run')
        return s
    rttm=TA/'references/only_words/rttms/test'/(sid+'.rttm')
    uem=TA/'references/uems/test'/(sid+'.uem')
    if digest(rttm)!=parent['rttm_sha256'] or digest(uem)!=parent['uem_sha256']:raise ValueError('Changed original reference')
    uv=[[float(line.split()[2]),float(line.split()[3])] for line in uem.read_text().splitlines()]
    turns=[]
    for i,line in enumerate(rttm.read_text().splitlines()):
        f=line.split()
        if f[:2]!=['SPEAKER',sid]:raise ValueError('Different reference session')
        start,length=map(float,f[3:5])
        turns.append(dict(utterance_id=f'{sid}:{i}',start=start,end=start+length,duration=length,speaker=f[7],annotation_kind='word-derived RTTM turn'))
    session=dict(dataset='ami',split='test',session=sid,leakage_group=sid[:-1],uem=uv,utterances=turns)
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='eda_ami_') as tmp:
        work=Path(tmp);audio_file,url=fetch_audio(client,sid,ch,work/'original.wav')
        if digest(audio_file)!=parent['input_sha256']:raise ValueError('Audio differs from the measured TA input')
        wav,sr=sf.read(audio_file,dtype='float32',always_2d=True)
        if sr!=16000 or wav.shape!=(parent['samples'],1):raise ValueError('Incompatible original microphone data')
        n=len(wav);gen=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f"{config['seed']}|ami|{sid}".encode()).digest()[:8],'little'))
        torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
        feature=features(wav,sr,frontend).to('cuda');torch.cuda.synchronize()
        ft=time.perf_counter()-t;t=time.perf_counter()
        with torch.inference_mode():
            logits=model(feature[None],generator=gen)
            count,segments=decode_segments(logits,n/sr,frontend.frame_shift/1000,
                  config['thresholds']['activity'],config['thresholds']['existence'])
            existence=logits['existence_logits'][0].tolist()
        torch.cuda.synchronize();mt=time.perf_counter()-t
        metric=diarization(turns,segments,uv,0.,False)
        score=nist_score(sid,dict(segments=segments),rttm,uem,work)
        if max(abs(metric[k]-v) for k,v in score.items())>.005001:raise ValueError('NIST parity failure')
    z=next(r for r in parent['receipts'] if r['profile']=='baseline')
    other=old/'baseline/metrics.json'
    if digest(other)!=z['metric_sha256']:raise ValueError('Changed TA scores')
    ta=read(other)
    ledger=attach_prediction(session,ch,'eda_baseline',segments,metric)
    tf=old/'baseline/turns.jsonl'
    if digest(tf)!=z['turns_sha256']:raise ValueError('Changed TA turns')
    with tf.open() as reader:
        before={r['utterance_id']:r for r in map(json.loads,reader)}
    if len(ledger)!=len(before):raise ValueError('Mismatched reference turns')
    with gzip.open(target/'turns.jsonl.gz','wt') as out:
        for r in ledger:
            prior=before[r['utterance_id']]
            if any(r[k]!=prior[k] for k in ['session','recording','ground_truth_speaker','start','end']):raise ValueError('Turn mismatch')
            r['ta_activity_recall']=prior['mapped_activity_recall']
            r['ta_miss_eda_covers']=prior['utterance_level_miss'] and r['mapped_activity_recall']>=.5
            r['ta_covered_eda_loses']=prior['mapped_activity_recall']>=.5 and r['mapped_activity_recall']<.5
            print(json.dumps(r),file=out)
    save(target/'prediction.json',dict(segments=segments,first_stop=count,existence_logits=existence,input_url=url))
    save(target/'metrics.json',dict(**metric,nist=score))
    row=dict(meeting=sid,channel=ch,series=sid[:-1],turns=len(ledger),reference_count=metric['reference_count'],
             ta_count=ta['first_stop'],eda_count=count,ref_s=metric['reference_speaker_seconds'],
             ta_error_s=ta['miss_seconds']+ta['false_alarm_seconds']+ta['confusion_seconds'],
             eda_error_s=metric['miss_seconds']+metric['false_alarm_seconds']+metric['confusion_seconds'],
             ta_misses=sum(t['utterance_level_miss'] for t in before.values()),eda_covers=sum(t['ta_miss_eda_covers'] for t in ledger),
             ta_covered=sum(t['mapped_activity_recall']>=.5 for t in before.values()),eda_loses=sum(t['ta_covered_eda_loses'] for t in ledger),
             frontend_s=ft,model_s=mt,audio_s=n/sr,peak_gpu_bytes=torch.cuda.max_memory_allocated())
    s=dict(inputs=source,row=row,files={n:digest(target/n) for n in ['turns.jsonl.gz','prediction.json','metrics.json']})
    save(rec,s)
    return s


def main():
    p=argparse.ArgumentParser();p.add_argument('scope',choices=['available_pair','all']);scope=p.parse_args().scope
    cfg=read(EDA_CFG);ta=read(TA/'protocol.json');names=ta['meetings'];inputs=ta['config']['inputs']
    if scope=='available_pair':
        names=[s for s in names if any((LOCAL/s/'audio'/(s+'.'+c+'.wav')).is_file() for c in inputs)]
        if not names:raise ValueError('No meeting with a local official microphone')
    if scope=='all' and len(names)!=16:raise ValueError('Unexpected AMI partition')
    model,front,ck=load_checkpoint(CK,'cuda');h=digest(CK)
    if model.config.attractor!='eda' or len(ck['averaging'])!=10 or any('ami:' in g.lower()
           for k in ['train_groups','dev_groups'] for g in ck['training_provenance'][k]):raise ValueError('EDA or training split mismatch')
    torch.manual_seed(cfg['seed']);torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    rows=[];checks={}
    with requests.Session() as client:
        client.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=(429,500,502,503,504))))
        for sid in names:
            for c in inputs:
                r=score_one(sid,c,model,front,cfg,client,h);rows.append(r['row']);checks[sid+'/'+c]=digest(ROOT/sid/c/'complete.json')
                print(sid,c,r['row']['eda_count'],flush=True)
    target=ROOT/scope;target.mkdir(exist_ok=True);df=pd.DataFrame(rows);df.to_csv(target/'meetings.csv',index=False)
    conditions=[]
    for ch,g in df.groupby('channel'):
        matrix=g.groupby('series')[['ref_s','ta_error_s','eda_error_s']].sum().to_numpy()
        v=matrix.sum(0);ci=None
        if len(matrix)>1:
            ds=matrix[np.random.default_rng(cfg['seed']).integers(0,len(matrix),(2000,len(matrix)))].sum(1)
            ci=np.quantile((ds[:,2]-ds[:,1])/ds[:,0],[.025,.975]).tolist()
        conditions.append(dict(channel=ch,meetings=len(g),reference_turns=int(g.turns.sum()),TA_DER=v[1]/v[0],
              EDA_DER=v[2]/v[0],paired_DER_difference_CI95=ci,TA_count_MAE=float((g.ta_count-g.reference_count).abs().mean()),
              EDA_count_MAE=float((g.eda_count-g.reference_count).abs().mean()),ta_misses=int(g.ta_misses.sum()),
              eda_covers=int(g.eda_covers.sum()),ta_covered=int(g.ta_covered.sum()),eda_loses=int(g.eda_loses.sum()),
              EDA_RTF=(g.model_s.sum()+g.frontend_s.sum())/g.audio_s.sum(),EDA_peak_bytes=int(g.peak_gpu_bytes.max())))
    save(target/'summary.json',dict(rows=conditions,receipts=checks,table_sha256=digest(target/'meetings.csv'),
         scope='Original AMI test audio, frozen 150-epoch local EDA and TA with separate reference mappings. Same EDA frame-order seed across paired microphones. Full meeting score, zero collar, overlap included. The reference turns measure activity. Both models lack original paper pretraining.'))


if __name__=='__main__':main()
