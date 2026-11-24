"""Evaluate the qualified NSD → WPE/cACGMM activity path on synchronized NOTSOFAR devices."""
import argparse
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf
from evaluation.io import digest,read_jsonl,write_jsonl
from evaluation.metrics import diarization
from evaluation.records import attach_prediction,ground_truth_records
from experiments import nsd_initialized_spatial as lsc,notsofar_original_word_scorer as organizer
from experiments.beyond_der_ami_analysis import nist_score
from experiments.notsofar_challenge_diarizers import official_reference
from experiments.notsofar_word_attribution import score_meeting
from scripts.notsofar_challenge_roster import MANIFEST,OUT as DEVICES
from scripts.serial_experiments import save

OUT=Path('results/metrics/notsofar_challenge_nsd_spatial')
SC=Path('results/metrics/notsofar_challenge_sc_nsd')
ASR=Path('results/metrics/notsofar_native_whisper')


def read(p):
    return json.loads(p.read_text())


def interleave(rec,wav):
    paths=rec['audio_paths']
    if len(paths)!=7 or rec['sample_rate']!=16000 or not rec.get('synchronization_evidence'):
        raise ValueError('Seven synchronized original channels required')
    with ExitStack() as stack:
        channels=[stack.enter_context(sf.SoundFile(p)) for p in paths]
        if len({(f.frames,f.samplerate,f.subtype,f.channels) for f in channels})!=1 or channels[0].subtype!='PCM_16' or channels[0].channels!=1:
            raise ValueError('Source PCM channels do not match')
        frames=channels[0].frames
        with sf.SoundFile(wav,mode='w',samplerate=16000,channels=7,subtype='PCM_16') as dest:
            for off in range(0,frames,65536):
                dest.write(np.column_stack([f.read(65536,dtype='int16') for f in channels]))
        for f in channels:f.seek(0)
        with sf.SoundFile(wav) as result:
            if result.frames!=frames:raise ValueError('Changed clock')
            for block in result.blocks(blocksize=65536,dtype='int16'):
                if any(not np.array_equal(f.read(len(block),dtype='int16'),block[:,j]) for j,f in enumerate(channels)):
                    raise ValueError('Interleaving changed samples or channel order')


def process(base,s,device,receipt,frequency_block=None):
    sid=s['session'];key=sid+'/'+device;nsd=SC/s['split']/key;d=base/key;d.mkdir(parents=True,exist_ok=True)
    parent=read(nsd/'complete.json')
    p=d/'complete.json'
    if p.is_file():
        v=read(p)
        if v.get('frequency_block') != frequency_block:raise ValueError('Different spatial frequency batch')
        if v['parent_sha256']!=receipt or any(digest(d/k)!=h for k,h in v['files'].items()):raise ValueError('Changed spatial output')
        return v
    if digest(nsd/'complete.json')!=receipt or any(digest(nsd/k)!=h for k,h in parent['files'].items()):raise ValueError('Damaged NSD input')
    rec=next(r for r in s['recordings'] if r['recording']==device)
    hashes=[digest(v) for v in rec['audio_paths']]
    if hashes[0]!=parent['source_sha256']:raise ValueError('Different reference channel')
    if s['split']=='test':
        r=next(r for r in read(DEVICES/'roster.json') if r['session']==sid and r['recording']==device)
        if hashes!=r['input_sha256']:raise ValueError('Different physical array')
    # Native worker expects one interleaved file and an NSD summary; both representations are lossless.
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='notsofar_spatial_') as tmp:
        tmp=Path(tmp);wav=tmp/'array.wav';begin=time.perf_counter();interleave(rec,wav)
        prep=time.perf_counter()-begin
        converted=tmp/'nsd';converted.mkdir()
        pred=read(nsd/'profiles.json')['SC_initialized_NSD'];meta=read(nsd/'frontend_metadata.json')
        args=dict(dataset='notsofar',session=sid,recording=device)
        weight=read(SC/s['split']/'protocol.json')['parent']['checkpoint_sha256']
        summary=dict(prediction=dict(**args,segments=pred,conditioning='estimated',checkpoint_sha256=weight,runtime_seconds=parent['model_and_stitch_s']),
            speakers=meta['speakers'],frontend_seconds=parent['seconds']-parent['model_and_stitch_s'])
        save(converted/'summary.json',summary);write_jsonl(converted/'predictions.jsonl',[summary['prediction']])
        with np.load(nsd/'posterior.npz') as z:
            y=z['probabilities']
            np.savez_compressed(converted/'stitched.npz',activity=y,boundaries_seconds=np.arange(y.shape[1]+1)*.01)
        run=tmp/'native';run.mkdir()
        entry=dict(split=s['split'],index=0,input=dict(**args,audio_path=str(wav),duration=rec['duration']),
            source_audio_sha256=digest(wav),nsd=str(converted),
            nsd_hashes={name:digest(converted/name) for name in ['summary.json','predictions.jsonl','stitched.npz']})
        save(run/'plan.json',[entry]);prot=dict(source_hashes={p:digest(p) for p in lsc.SOURCES},plan_sha256=digest(run/'plan.json'))
        save(run/'protocol.json',prot)
        cmd=['.venv-gpu/bin/python','-u','-m','experiments.nsd_initialized_spatial','child','--root',str(run),'--index','0']
        if frequency_block is not None:cmd.extend(['--frequency-block',str(frequency_block)])
        with (d/'spatial.log').open('a') as log:
            subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
        native=run/s['split']/'000';result=read(native/'run.json')
        # Native window and hash metadata refer to the transient working path. Persist window means,
        # source hashes and an explicit map to the final outputs used for every downstream score.
        for f in ['activity.npz','prediction.json','run.json',*(k.name for k in sorted(native.glob('window_*.npz')))]:shutil.copyfile(native/f,d/f)
        if any(digest(d/Path(k).name)!=h for k,h in result['artifact_hashes'].items()):raise ValueError('Native output changed')
        for w in result['windows']:
            if digest(d/Path(w['statistics']).name)!=w['sha256']:raise ValueError('Changed window statistics')
        profiles={'NSD_spatial':read(d/'prediction.json')['segments']};save(d/'profiles.json',profiles)
        ref,uem=official_reference(s,tmp);m=diarization(s['utterances'],profiles['NSD_spatial'],s['uem'],0.,False)
        independent=nist_score('input',dict(segments=profiles['NSD_spatial']),ref,uem,tmp)
        if max(abs(m[k]-v) for k,v in independent.items())>.005001:raise ValueError('Independent NIST scorer disagrees')
        with gzip.open(d/'per_turn.jsonl.gz','wt') as f:
            for row in attach_prediction(s,device,'NSD_spatial',profiles['NSD_spatial'],m):
                row.update(channel_subset=list(range(7)),runtime=parent['seconds']+result['additional_seconds']+prep)
                f.write(json.dumps(row,allow_nan=False)+'\n')
        save(d/'input.json',dict(ordered_paths=rec['audio_paths'],ordered_hashes=hashes,physical_channels=rec['channel_order'],
            materialized_sha256=entry['source_audio_sha256'],native_entry=entry,native_protocol=prot,command=cmd))
    save(d/'metrics.json',dict(**m,nist=independent))
    files=['activity.npz','prediction.json','run.json','input.json','per_turn.jsonl.gz','metrics.json','profiles.json',*(Path(w['statistics']).name for w in result['windows'])]
    row=dict(session=sid,device=device,parent_sha256=receipt,code_sha256=digest(__file__),files={k:digest(d/k) for k in files},
        seconds=parent['seconds']+result['additional_seconds']+prep,spatial_seconds=result['additional_seconds'],interleave_verify_seconds=prep,source_seconds=rec['duration'])
    if frequency_block is not None:row['frequency_block']=frequency_block
    save(p,row)
    return row


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],required=True);ap.add_argument('--first-pair',action='store_true');a=ap.parse_args()
    base=OUT/a.split;base.mkdir(parents=True,exist_ok=True)
    sroot=SC/a.split;afile=ASR/a.split/('first_pair.json' if a.first_pair else 'inference_complete.json')
    nfile=sroot/('first_pair.json' if a.first_pair else 'completion.json')
    native=read(nfile);words=read(afile)
    if set(words['receipts'])!=set(native['receipts']):raise ValueError('Different original recording cohorts')
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']==a.split}
    if a.split=='test' and not (OUT/'dev/scores/summary.json').exists():raise ValueError('Development integration required')
    result=[];proof={};expected=2 if a.first_pair or a.split=='dev' else 160
    for key,h in sorted(native['receipts'].items()):
        sid,device=key.split('/');s=sessions[sid];d=base/key;w=ASR/a.split/key
        rr=process(base,s,device,h)
        if digest(w/'complete.json')!=words['receipts'][key] or read(w/'complete.json')['input_sha256']!=read(d/'input.json')['ordered_hashes'][0]:raise ValueError('Different ASR and spatial mixtures')
        temp=d/'words';temp.mkdir(exist_ok=True)
        for k in ['ctm.jsonl','complete.json']:
            if not (temp/k).is_file():os.link(w/k,temp/k)
            if digest(temp/k)!=digest(w/k):raise ValueError('Mismatched words')
        profiles=read(d/'profiles.json');score_meeting(temp,s,profiles,{r['utterance_id']:r for r in ground_truth_records(s)})
        pub=base/'organizer'/device
        with patch.object(organizer,'OUT',pub):organizer.grade(temp,s,profiles)
        official=pub/a.split/sid/'scores.json'
        o=read(official)['conditions'][0];m=read(d/'metrics.json')
        result.append(dict(session=sid,device=device,errors=o['tc_errors'],words=o['tc_words'],miss=m['miss_seconds'],fa=m['false_alarm_seconds'],cf=m['confusion_seconds'],ref=m['reference_speaker_seconds'],
            JER=m['JER'],count_AE=m['count_absolute_error'],spatial_seconds=rr['spatial_seconds'],whole_seconds=rr['seconds']+read(w/'complete.json')['seconds'],audio_seconds=rr['source_seconds']))
        proof[key]=dict(activity=digest(d/'complete.json'),official=digest(official),timed=digest(temp/'word_scores.json'))
        print('spatial+asr',key,len(proof),expected,flush=True)
    if len(proof)!=expected:raise ValueError('Incomplete cohort')
    out=base/('scores_first_pair' if a.first_pair else 'scores');out.mkdir(exist_ok=True)
    df=pd.DataFrame(result);table=out/'device_metrics.csv';df.to_csv(table,index=False)
    vals=df.groupby('session')[['miss','fa','cf','ref','errors','words']].sum().to_numpy();s=vals.sum(0)
    boots=vals[np.random.default_rng(2026).integers(0,len(vals),(2000,len(vals)))].sum(1)
    save(out/'summary.json',dict(devices=expected,meetings=len(vals),DER=sum(s[:3])/s[3],organizer_tcpWER=s[4]/s[5],reference_words=int(s[5]),word_errors=int(s[4]),
        interval_DER=np.quantile(boots[:,:3].sum(1)/boots[:,3],[.025,.975]).tolist() if len(vals)>1 else None,
        interval_tcpWER=np.quantile(boots[:,4]/boots[:,5],[.025,.975]).tolist() if len(vals)>1 else None,
        stage_RTF=df.whole_seconds.sum()/df.audio_seconds.sum(),table_sha256=digest(table),receipts=proof,inputs={str(p):digest(p) for p in [nfile,afile]},
        scope='Actual seven-channel native WPE/cACGMM from estimated NSD, MCA Eqs9–13. Original raw-channel Whisper words with predicted activity assignment. Exact source-image separation/RTM, audio enhancement and adapted ASR remain distinct.'))


if __name__=='__main__':main()
