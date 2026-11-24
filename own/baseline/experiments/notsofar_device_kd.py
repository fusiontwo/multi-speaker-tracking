"""Five native NSD adaptation epochs and organizer scoring on actual evaluation devices."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import kaldiio
import numpy as np
import torch
from baselines.mca_dcf_ds.adaptation_corpus import validate_features
from baselines.mca_dcf_ds.adaptation_data import array_hash,render
from baselines.mca_dcf_ds.adaptation_session_features import native_fbank
from baselines.mca_dcf_ds.session_nsd import BANK
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd
from evaluation.io import digest,read_jsonl,write_jsonl
from evaluation.metrics import diarization
from evaluation.records import attach_prediction
from experiments.beyond_der_ami_analysis import nist_score
from experiments.notsofar_adaptation_synthesis import OUT,SC,M,read,physical_pool
from experiments.notsofar_precursor import NATIVE,PARENT,infer
from experiments.notsofar_challenge_diarizers import official_reference
from scripts.notsofar_challenge_roster import MANIFEST
from scripts.serial_experiments import save

TEACHER=M/'mca_reconstructed_teacher'


def prepare(s,rec,d,front,corpus):
    synth=d/'synthesis';src=read(synth/'complete.json')
    pool=read(synth/'pool.json')['pool'];bank=physical_pool(rec,pool);indexed={r['segment_id']:r for r in pool}
    if any(array_hash(bank[i])!=r['waveform_sha256'] for i,r in indexed.items()):raise ValueError('Changed source segment')
    fm=read(front/'metadata.json')
    with np.load(front/'features.npz') as z:emb=z['ivectors'].copy()
    source_feature=digest(front/'features.npz');rows=[];excluded={}
    with gzip.open(synth/'recipes.jsonl.gz','rt') as rf,gzip.open(synth/'rendered.jsonl.gz','rt') as mf:
        for recipe,m in zip(map(json.loads,rf),map(json.loads,mf),strict=True):
            i=m['mixture_id']
            if recipe['mixture_id']!=i:raise ValueError('Changed synthetic mixture order')
            if not m['fits_native_training']:continue
            out=corpus/f'{i:05d}';out.mkdir(exist_ok=True)
            complete=out/'complete.json'
            if complete.is_file():
                row=read(complete)
                if row['features_sha256']!=digest(out/'features.npz') or row['metadata_sha256']!=digest(out/'metadata.json'):
                    raise ValueError('Incomplete native feature checkpoint')
                rows.append(row);continue
            audio=render(recipe,bank)
            if array_hash(audio)!=m['waveform_sha256']:raise ValueError('Equation 14 waveform replay differs')
            with tempfile.TemporaryDirectory(dir=corpus) as tmp:
                commands=[];fb=native_fbank(Path(tmp),audio,commands)
            if len(fb)!=m['native_frames']:raise ValueError('Real native frame count differs from released snip-edges clock')
            speakers=sorted({e['speaker_id'] for e in recipe['events']})
            labels=np.zeros((len(speakers),len(fb)),np.float32)
            for e in recipe['events']:
                r=indexed[e['segment_id']];start=e['offset_sample'];length=r['end_sample']-r['start_sample']
                # Use the same 10 ms truncation as the predecessor LibriCSS native feature profile.
                begin=start/16000;end=(start+length)/16000
                first=int(begin*1000/10);last=first+int((end-begin)*1000/10)
                labels[speakers.index(e['speaker_id']),first:last]=1
            if not (labels.sum(1)>0).all():
                excluded[str(i)]='A sampled identity has zero active frames on the native clock';continue
            arrays=dict(fbank=fb,ivectors=np.stack([emb[fm['speakers'].index(k)] for k in speakers]),initial_activity=labels)
            meta=dict(dataset='notsofar_adaptation_synthesis',session=s['session'],recording=rec['recording'],speakers=speakers,
                      fbank_provenance=fm['fbank_provenance'],source_enrollment_sha256=source_feature,
                      waveform_sha256=m['waveform_sha256'],conditioning='estimated')
            starts=validate_features(arrays,meta);np.savez_compressed(out/'features.npz',**arrays)
            save(out/'metadata.json',meta);save(out/'commands.json',{'commands':commands})
            row=dict(mixture_id=i,status='completed',frames=len(fb),training_windows=len(starts),
                     metadata_sha256=digest(out/'metadata.json'),features_sha256=digest(out/'features.npz'),commands_sha256=digest(out/'commands.json'))
            save(complete,row);rows.append(row)
    write_jsonl(corpus/'mixtures.jsonl',rows)
    if len(rows)+len(excluded)!=src['eligible_native_mixtures']:raise ValueError('Lost eligible mixture')
    protocol=dict(synthesis_sha256=digest(synth/'complete.json'),source_enrollment_sha256=source_feature,
                  source_implementation=digest(__file__),training_clock='native 10 ms; 800 frames with 400-frame hop')
    save(corpus/'protocol.json',protocol)
    counts=dict(dataset='notsofar',source_recording=s['session'],source_split=s['split'],expected_mixtures=len(rows),
                completed_mixtures=len(rows),training_windows=sum(r['training_windows'] for r in rows),
                manifest_sha256=digest(corpus/'mixtures.jsonl'),status='complete_native_feature_corpus',excluded_after_native_clock=excluded)
    save(corpus/'summary.json',counts)
    return counts


def device(key,s,source_sha,keep_model, root=OUT, teacher=TEACHER):
    sid,dev=key.split('/');split=s['split'];d=root/split/key;out=d/'adapted';out.mkdir(exist_ok=True)
    synthesis=d/'synthesis/complete.json';parent=SC/split/key;words=NATIVE/split/key
    if digest(synthesis)!=source_sha:raise ValueError('Changed target-device synthesis')
    signature=dict(synthesis=source_sha,teacher=digest(teacher/'selected.pt'),parent=digest(parent/'complete.json'),
                   words=digest(words/'complete.json'),runner=digest(__file__),optimizer=digest('baselines/mca_dcf_ds/train_adaptation.py'))
    marker=out/'complete.json'
    if marker.exists():
        r=read(marker)
        if signature!=r['inputs'] or any(digest(out/p)!=h for p,h in r['files'].items()):raise ValueError('Changed adapted result')
        return r
    src=read(synthesis);rec=next(r for r in s['recordings'] if r['recording']==dev)
    work=Path('/dev/shm/multispeaker_notsofar_device_kd')
    if root != OUT:
        import hashlib
        work=work/hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    work=work/split/sid/dev;work.mkdir(parents=True,exist_ok=True)
    front=work/'front';corpus=work/'corpus';corpus.mkdir(exist_ok=True)
    tic=time.perf_counter()
    if not (front/'metadata.json').exists():
        if front.exists():front.rename(work/('interrupted_front_'+str(time.time_ns())))
        cmd=['.venv/bin/python','-m','baselines.mca_dcf_ds.kaldi_features','--dataset','notsofar','--session',sid,
             '--recording',dev,'--channel','0','--prior',str(parent/'sc_prior.json'),'--output',str(front),'--fbank-frame-shift-ms','10']
        with (out/'frontend.log').open('a') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    meta=read(front/'metadata.json');original=read(parent/'frontend_metadata.json')
    if any(meta[k]!=original[k] for k in ['channel','audio_path','speakers','fbank_shape','ivectors_shape','prior_sha256']):
        raise ValueError('Different ASR source or speaker enrollment')
    sizes=prepare(s,rec,d,front,corpus)
    for n in ['protocol.json','mixtures.jsonl','summary.json']:shutil.copyfile(corpus/n,out/('feature_'+n))
    times=time.perf_counter()-tic;files=['feature_protocol.json','feature_mixtures.jsonl','feature_summary.json']
    ordered={k:digest(out/k) for k in files}
    if not sizes['training_windows']:
        result=dict(inputs=signature,files=ordered,session=sid,device=dev,status='no_native_eight_second_windows',windows=0,epochs=0)
        save(marker,result);shutil.rmtree(work);return result
    train=work/'optimization'
    args=[sys.executable,'-u','-m','baselines.mca_dcf_ds.train_adaptation','--corpus',str(corpus),'--student',str(PARENT),
          '--teacher',str(teacher/'selected.pt'),'--teacher-manifest',str(teacher/'teacher_manifest.json'),
          '--batch-size','4','--output',str(train),'--resume']
    if not (train/'completion.json').exists():
        with (out/'training.log').open('a') as log:subprocess.run(args,check=True,stdout=log,stderr=subprocess.STDOUT)
    done=read(train/'completion.json');weight=train/'latest.pt'
    if done['epochs']!=5 or done['examples']!=5*sizes['training_windows'] or digest(weight)!=done['checkpoint_sha256']:
        raise ValueError('Incomplete recording-specific optimization')
    with kaldiio.ReadHelper('ark:'+BANK) as reader:bank=np.stack([v for _,v in reader]).reshape(-1,100)
    model,_=load_predecessor_nsd(weight);model.eval();torch.set_num_threads(2)
    arr,segments,_,inference_s=infer(front,model,bank)
    with np.load(parent/'posterior.npz') as z:
        if any(not np.array_equal(z[k],arr[k]) for k in ['slots','coverage','starts']):raise ValueError('Different speaker/clock support')
    del model;torch.cuda.empty_cache();np.savez_compressed(out/'posterior.npz',**arr)
    profiles={'before':read(parent/'profiles.json')['SC_initialized_NSD'],'after':segments}
    save(out/'profiles.json',profiles)
    old=read(parent/'metrics.json')['SC_initialized_NSD'];before={};metrics={}
    with tempfile.TemporaryDirectory() as tmp,gzip.open(out/'turns.jsonl.gz','wt') as stream:
        tmp=Path(tmp);ref,uem=official_reference(s,tmp)
        for name,seg in profiles.items():
            score=diarization(s['utterances'],seg,s['uem'],0.,False);nist=nist_score('input',dict(segments=seg),ref,uem,tmp)
            if max(abs(score[k]-v) for k,v in nist.items())>.005001:raise ValueError('NIST score mismatch')
            metrics[name]=dict(**score,nist=nist)
            for row in attach_prediction(s,dev,name,seg,dict(score,mapping=old['mapping'])):
                id_=row['utterance_id'];new=row['mapped_activity_recall']
                if name=='before':before[id_]=new
                row.update(before_recall=before[id_],recovery_success=before[id_]<.05 and new>=.5,
                           previously_covered_damaged=before[id_]>=.5 and new<.5,recovery_action=name,channel_subset=[0],
                           spatial_prior_channels=list(range(7)))
                print(json.dumps(row,allow_nan=False),file=stream)
    save(out/'metrics.json',metrics);save(out/'commands.json',dict(training=args))
    for n in ['completion.json','epochs.json','protocol.json']:shutil.copyfile(train/n,out/('training_'+n))
    subprocess.run(['.venv/bin/python','-m','experiments.notsofar_device_kd','--split',split,'--grade-device',key,'--output',str(root)],check=True)
    files+=['posterior.npz','profiles.json','turns.jsonl.gz','metrics.json','commands.json','training_completion.json','training_epochs.json','training_protocol.json','organizer/'+split+'/'+sid+'/scores.json']
    if keep_model:
        saved=torch.load(weight,map_location='cpu',weights_only=True)
        tmp=out/'model.pt.tmp';torch.save(dict(model=saved['model'],configs=saved['configs']),tmp);tmp.replace(out/'model.pt');files.append('model.pt')
    history=read(train/'epochs.json')
    result=dict(inputs=signature,files={p:digest(out/p) for p in files},session=sid,device=dev,status='scored_five_epochs',
                windows=sizes['training_windows'],epochs=5,training_examples=done['examples'],full_optimizer_sha256=done['checkpoint_sha256'],
                kept_inference_checkpoint=keep_model,training_seconds=sum(r['seconds'] for r in history),
                peak_gpu_bytes=max(r['peak_gpu_bytes'] for r in history),feature_preparation_this_attempt_s=times,
                source_seconds=rec['duration'],inference_s=inference_s,prior_synthesis_s=src['synthesis_seconds'])
    save(marker,result)
    shutil.rmtree(work)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--split',required=True,choices=['dev','test']);p.add_argument('--first-pair',action='store_true')
    p.add_argument('--grade-device')
    p.add_argument('--replay-device', help='Replay a previously synthesized device in a separate output directory')
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--teacher', type=Path, default=TEACHER)
    a=p.parse_args()
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']==a.split}
    if a.grade_device:
        from experiments import notsofar_original_word_scorer as organizer
        sid,dev=a.grade_device.split('/')
        if dev not in {r['recording'] for r in sessions[sid]['recordings']}:raise ValueError('Unknown recording')
        d=a.output/a.split/sid/dev/'adapted'
        with patch.object(organizer,'OUT',d/'organizer'):
            organizer.grade(NATIVE/a.split/sid/dev,sessions[sid],read(d/'profiles.json'))
        return
    if a.replay_device:
        if a.output.resolve() == OUT.resolve():
            p.error('--replay-device needs a separate output directory')
        cohort=read(OUT/a.split/('scores_first_pair' if a.first_pair else 'scores')/'synthesis.json')
        source_sha=cohort['receipts'][a.replay_device]
        sid, dev=a.replay_device.split('/')
        source=(OUT/a.split/sid/dev/'synthesis').resolve()
        if digest(source/'complete.json') != source_sha:
            raise ValueError('Source synthesis is different from registered recipe')
        folder=a.output/a.split/sid/dev
        folder.mkdir(exist_ok=True, parents=True)
        link=folder/'synthesis'
        if not link.exists():
            link.symlink_to(source, target_is_directory=True)
        if link.resolve()!=source:
            raise ValueError('Unexpected replay synthesis directory')
        device(a.replay_device,sessions[sid],source_sha,True,root=a.output,teacher=a.teacher)
        return
    if a.output != OUT or a.teacher != TEACHER:
        p.error('Set --replay-device when overriding the adaptation run')
    folder=OUT/a.split/('scores_first_pair' if a.first_pair else 'scores')
    cohort=read(folder/'synthesis.json')
    if a.split=='test' and not (OUT/'dev/scores/KD.json').exists():raise ValueError('Development integration required')
    receipts={};rows=[]
    for i,(key,h) in enumerate(sorted(cohort['receipts'].items())):
        sid,dev=key.split('/');r=device(key,sessions[sid],h,keep_model=(i==0))
        d=OUT/a.split/key/'adapted';receipts[key]=digest(d/'complete.json')
        if r['epochs']:
            scores={v['profile']:v for v in read(d/'organizer'/a.split/sid/'scores.json')['conditions']}
            with gzip.open(d/'turns.jsonl.gz','rt') as f:turns=[v for v in map(json.loads,f) if v['baseline_prediction']=='after']
            metrics=read(d/'metrics.json')
            rows.append(dict(session=sid,device=dev,windows=r['windows'],training_s=r['training_seconds'],peak_bytes=r['peak_gpu_bytes'],
                  before_DER=metrics['before']['DER'],after_DER=metrics['after']['DER'],ref_s=metrics['before']['reference_speaker_seconds'],
                  before_errors=scores['before']['tc_errors'],after_errors=scores['after']['tc_errors'],words=scores['after']['tc_words'],
                  misses=sum(t['before_recall']<.05 for t in turns),recovered=sum(t['recovery_success'] for t in turns),
                  covered=sum(t['before_recall']>=.5 for t in turns),damaged=sum(t['previously_covered_damaged'] for t in turns)))
        print(key,r['status'],flush=True)
    save(folder/'KD.json',dict(devices=len(receipts),adapted_devices=len(rows),receipts=receipts,rows=rows,
         scope='Whole-recording transductive adaptation, commercial-free public SC initialization, local separately trained teacher, genuine channel-zero enrollment and seven-channel pseudo-label synthesis, original organizer ASR. Checkpoints are retained for the first roster entry of each split. Each adapted recording retains the exact optimizer checksum.'))


if __name__=='__main__':main()
