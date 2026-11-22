"""Run published probability fusion on genuine physical channels with a common estimated prior."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from unittest.mock import patch

import kaldiio
import numpy as np
import pandas as pd
import torch
from baselines.mca_dcf_ds.channel_fusion import fuse
from baselines.mca_dcf_ds.session_nsd import BANK,binary_segments
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd
from evaluation.io import digest,read_jsonl
from evaluation.metrics import diarization
from evaluation.records import attach_prediction
from experiments.beyond_der_ami_analysis import nist_score
from experiments.notsofar_challenge_diarizers import official_reference
from experiments.notsofar_precursor import infer,read,OUT as SC,PARENT,NATIVE
from scripts.notsofar_challenge_roster import MANIFEST
from scripts.serial_experiments import save

OUT=Path('results/metrics/notsofar_channel_fusion')
CFG=Path('configs/notsofar_channel_fusion.json')


def channel_posterior(index, paths, parent, dest, model, bank):
    folder=dest/f'ch{index}';folder.mkdir(exist_ok=True)
    receipt=folder/'complete.json'
    prior=parent/'sc_prior.json'
    provenance=dict(source_audio=digest(paths[index]),prior=digest(prior),index=index)
    if receipt.is_file():
        saved=read(receipt)
        if saved['source']!=provenance or any(digest(folder/p)!=h for p,h in saved['files'].items()):
            raise ValueError('Changed channel posterior or source')
        return saved
    if not index:
        for src,dst in [('posterior.npz','posterior.npz'),('frontend_metadata.json','metadata.json'),('frontend_commands.json','commands.json')]:
            shutil.copyfile(parent/src,folder/dst)
        seconds=read(parent/'complete.json')['seconds']-read(parent/'sc_metadata.json')['seconds']
    else:
        meta=read(parent/'frontend_metadata.json')
        start=time.perf_counter()
        with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='notsofar_native_channel_') as tmp:
            front=Path(tmp)/'kaldi'
            cmd=['.venv/bin/python','-m','baselines.mca_dcf_ds.kaldi_features','--dataset','notsofar',
                 '--session',meta['session'],'--recording',meta['recording'],'--prior',str(prior),'--channel',str(index),
                 '--output',str(front),'--fbank-frame-shift-ms','10']
            with (folder/'frontend.log').open('w') as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
            arr,_,_,_=infer(front,model,bank)
            for n in ['commands.json','metadata.json']:shutil.copyfile(front/n,folder/n)
            np.savez_compressed(folder/'posterior.npz',**arr)
            seconds=time.perf_counter()-start
    m=read(folder/'metadata.json')
    if m['channel']!=index or Path(m['audio_path']).resolve()!=Path(paths[index]).resolve() or m['prior_sha256']!=provenance['prior']:
        raise ValueError('Physical channel or prior identity mismatch')
    row=dict(source=provenance,seconds=seconds,files={n:digest(folder/n) for n in ['posterior.npz','metadata.json','commands.json']})
    save(receipt,row)
    return row


def run_device(key,s,model,bank,cfg,parent_sha,word_sha):
    sid,device=key.split('/')
    dest=OUT/s['split']/key;dest.mkdir(exist_ok=True,parents=True)
    parent=SC/s['split']/key;words=NATIVE/s['split']/key
    if parent_sha!=digest(parent/'complete.json') or word_sha!=digest(words/'complete.json'):
        raise ValueError('Parent evidence mismatch')
    signature=dict(config=digest(CFG),driver=digest(__file__),native_inference=digest('experiments/notsofar_precursor.py'),
                   fusion=digest('baselines/mca_dcf_ds/channel_fusion.py'),checkpoint=digest(PARENT),parent=parent_sha,words=word_sha)
    done=dest/'complete.json'
    if done.is_file():
        r=read(done)
        if r['inputs']!=signature or any(digest(dest/p)!=h for p,h in r['files'].items()):raise ValueError('Changed fusion run')
        return r
    rec=next(r for r in s['recordings'] if r['recording']==device)
    paths=rec['audio_paths']
    if rec['channels']!=len(paths) or len(paths)!=7 or rec['sample_rate']!=16000:
        raise ValueError('Actual seven-microphone array required')
    if read(words/'complete.json')['input_sha256']!=digest(paths[0]):raise ValueError('Different reference microphone')
    channels=[];times=[];artifacts=[];common=None
    for i in range(7):
        receipt=channel_posterior(i,paths,parent,dest,model,bank);folder=dest/f'ch{i}'
        artifacts+=['ch'+str(i)+'/complete.json']
        times.append(receipt['seconds'])
        with np.load(folder/'posterior.npz') as z:
            slots=(z['starts'],z['slots'])
            if common is None:common=slots
            if any(not np.array_equal(a,b) for a,b in zip(common,slots)):raise ValueError('Cross-channel decoder slots differ')
            y=z['probabilities']
            channels.append(dict(channel=i,speakers=read(folder/'metadata.json')['speakers'],activity=y,
                                 boundaries_seconds=np.arange(y.shape[1]+1)*.01,speaker_coverage=z['coverage']))
    initial=read(parent/'metrics.json')['SC_initialized_NSD']
    stage=read(parent/'sc_metadata.json')['seconds'];asr=read(words/'complete.json')['seconds']
    led=dest/'coverage.jsonl.gz';scores=[];profiles={};before={}
    with tempfile.TemporaryDirectory() as tmp,gzip.open(led,'wt') as stream:
        work=Path(tmp);ref,uem=official_reference(s,work)
        for sub in cfg['subsets']:
            group=[channels[i] for i in sub];name='ch_'+'_'.join(map(str,sub))
            start=time.perf_counter()
            y=fuse(group) if len(sub)>1 else group[0]['activity']
            seg=binary_segments(y>cfg['frame_threshold'],group[0]['speakers'],group[0]['boundaries_seconds'])
            elapsed=time.perf_counter()-start
            metrics=diarization(s['utterances'],seg,s['uem'],0.,False)
            other=nist_score('input',dict(segments=seg),ref,uem,work)
            if max(abs(metrics[k]-v) for k,v in other.items())>.005001:raise ValueError('NIST scorer disagrees')
            profiles[name]=seg
            if sub==[0] and (seg!=read(parent/'profiles.json')['SC_initialized_NSD'] or metrics['DER']!=initial['DER']):
                raise ValueError('Channel-zero native reference differs')
            fixed=dict(metrics,mapping=initial['mapping'])
            rows=attach_prediction(s,device,name,seg,fixed)
            if sub==[0]:before={r['utterance_id']:r['mapped_activity_recall'] for r in rows}
            cost=stage+sum(times[i] for i in sub)+elapsed
            for r in rows:
                old=before[r['utterance_id']];new=r['mapped_activity_recall']
                r.update(before_recall=old,channel_subset=sub,recovery_action=name,recovery_success=old<.05 and new>=.5,
                         previously_covered_damaged=old>=.5 and new<.5,runtime=cost,identity_scope='Fixed reference-channel speaker assignment')
                stream.write(json.dumps(r,allow_nan=False)+'\n')
            scores.append(dict(profile=name,session=sid,device=device,channels=len(sub),miss_s=metrics['miss_seconds'],
                               fa_s=metrics['false_alarm_seconds'],cf_s=metrics['confusion_seconds'],ref_s=metrics['reference_speaker_seconds'],
                               initially_missed=sum(r['before_recall']<.05 for r in rows),recovered=sum(r['recovery_success'] for r in rows),
                               initially_covered=sum(r['before_recall']>=.5 for r in rows),damaged=sum(r['previously_covered_damaged'] for r in rows),
                               estimated_serial_seconds=cost+asr,audio_seconds=rec['duration']))
    save(dest/'profiles.json',profiles)
    subprocess.run(['.venv/bin/python','-m','experiments.notsofar_channel_fusion','--split',s['split'],
                    '--grade-device',key],check=True)
    official=Path('organizer')/s['split']/sid/'scores.json'
    rates={r['profile']:r for r in read(dest/official)['conditions']}
    if set(rates)!=set(profiles):raise ValueError('Wrong organizer profile set')
    for r in scores:
        v=rates[r['profile']];r.update(word_errors=v['tc_errors'],words=v['tc_words'])
    save(dest/'scores.json',scores)
    artifacts+=['coverage.jsonl.gz','profiles.json','scores.json',str(official)]
    receipt=dict(inputs=signature,files={p:digest(dest/p) for p in artifacts})
    save(done,receipt)
    return receipt


def main():
    p=argparse.ArgumentParser();p.add_argument('--split',required=True,choices=['dev','test']);p.add_argument('--first-pair',action='store_true')
    p.add_argument('--grade-device',metavar='MEETING/DEVICE',help='Run the organizer scorer in its native CPU environment')
    a=p.parse_args();cfg=read(CFG)
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']==a.split}
    if a.grade_device:
        from experiments import notsofar_original_word_scorer as organizer
        sid,device=a.grade_device.split('/')
        if device not in {r['recording'] for r in sessions[sid]['recordings']}:raise ValueError('Unknown device')
        d=OUT/a.split/sid/device
        with patch.object(organizer,'OUT',d/'organizer'):
            organizer.grade(NATIVE/a.split/sid/device,sessions[sid],read(d/'profiles.json'))
        return
    if cfg['subsets'][0]!=[0]:raise ValueError('Register the reference channel first')
    root=OUT/a.split
    if a.split=='test' and not (OUT/'dev/scores/summary.json').is_file():raise ValueError('Development scoring required')
    native=read(NATIVE/a.split/('first_pair.json' if a.first_pair else 'inference_complete.json'))['receipts']
    parents=read(SC/a.split/('first_pair.json' if a.first_pair else 'completion.json'))['receipts']
    if set(native)!=set(parents):raise ValueError('Different ASR and diarization rosters')
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);torch.set_num_threads(2)
    model,_=load_predecessor_nsd(PARENT);model.eval()
    with kaldiio.ReadHelper('ark:'+BANK) as reader:bank=np.stack([v for _,v in reader]).reshape(-1,100)
    data=[];hashes={}
    for key in sorted(native):
        run_device(key,sessions[key.split('/')[0]],model,bank,cfg,parents[key],native[key])
        data.extend(read(root/key/'scores.json'));hashes[key]=digest(root/key/'complete.json')
        print(key,len(hashes),flush=True)
    df=pd.DataFrame(data);out=root/('scores_first_pair' if a.first_pair else 'scores');out.mkdir(exist_ok=True)
    table=out/'device_scores.csv';df.to_csv(table,index=False)
    rows=[]
    for name,g in df.groupby('profile'):
        totals=g.groupby('session')[['miss_s','fa_s','cf_s','ref_s','word_errors','words']].sum().to_numpy()
        v=totals.sum(0);boot=totals[np.random.default_rng(cfg['seed']).integers(0,len(totals),(2000,len(totals)))].sum(1)
        ci=np.quantile((boot[:,:3].sum(1)/boot[:,3]),[.025,.975]).tolist() if len(totals)>1 else None
        rows.append(dict(profile=name,DER=v[:3].sum()/v[3],DER_CI95=ci,tcpWER=v[4]/v[5],words=int(v[5]),
                         initially_missed=int(g.initially_missed.sum()),recovered=int(g.recovered.sum()),damaged=int(g.damaged.sum()),
                         initially_covered=int(g.initially_covered.sum()),sum_stage_RTF=g.estimated_serial_seconds.sum()/g.audio_seconds.sum()))
    save(out/'summary.json',dict(devices=len(native),meetings=df.session.nunique(),profiles=rows,table_sha256=digest(table),
         receipts=hashes,scope='Fixed channel-zero estimated SC prior and original single-channel NSD. Sum of measured serial stages includes common ASR and SC. All actions share the same native words. Device copies count as one meeting for resampling.'))


if __name__=='__main__':main()
