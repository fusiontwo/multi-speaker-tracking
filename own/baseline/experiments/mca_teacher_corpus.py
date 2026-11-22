"""Form teacher supervision from actual annotated single-speaker regions on training arrays."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np
from baselines.mca_dcf_ds.adaptation_data import array_hash,render,sample_pool,schedule,load_scheduler
from baselines.mca_dcf_ds.adaptation_session_features import native_fbank
from baselines.mca_dcf_ds.adaptation_corpus import training_starts
from evaluation.io import digest,load_audio,read_jsonl
from evaluation.intervals import activity_segments,by_speaker
from scripts.serial_experiments import save

CFG=Path('configs/mca_reconstructed_teacher.json')
MANIFEST=Path('results/manifests/sessions.jsonl')
OUT=Path('results/metrics/mca_reconstructed_teacher_corpus')


def prepare(session,idx,cfg,work,target):
    sid=session['session']; rec=sorted(session['recordings'],key=lambda r:(-r['channels'],r['recording']))[0]
    if rec['channels']!=7 or rec['sample_rate']!=16000:raise ValueError('Unverified native array input')
    speech=by_speaker(session['utterances'],session['uem'])
    eligible=[]
    for lo,hi,active in activity_segments(speech,session['uem']):
        if len(active)!=1 or hi-lo<cfg['minimum_exclusive_s']:continue
        eligible.append(dict(segment_id=len(eligible),speaker_id=next(iter(active)),start_sample=round(16000*lo),end_sample=round(16000*hi)))
    usable=sorted({e['speaker_id'] for e in eligible})
    seed=cfg['seed']+idx
    pool,short=sample_pool(eligible,usable,cfg['target_segments_per_speaker'],random.Random(seed))
    recipe=schedule(pool,16000,seed,cfg['overlap'],cfg['silence_probability'],cfg['silence_range_s'],load_scheduler())
    source_by_id={e['segment_id']:e for e in pool}
    bank={k:load_audio(rec,e['start_sample']/16000,e['end_sample']/16000)[0] for k,e in source_by_id.items()}
    mixture=render(recipe,bank);del bank
    # Apply exactly one scale across all channels only if signed PCM16 would overflow.
    gain=min(1.,32767/(32768*max(float(np.abs(mixture).max()),1e-10)))
    mono=np.rint(mixture[:,:1].astype(np.float64)*gain*32768).astype(np.int16).astype(np.float32)/32768
    source_hash=array_hash(mixture);del mixture
    commands=[];fbank=native_fbank(work,mono,commands)
    prior=dict(dataset='notsofar',session=sid,recording=rec['recording'],conditioning='oracle',
        provenance=dict(split=session['split'],ref_sha256=session['annotation_sha256'],role='training/development enrollment from annotated solo speech'),
        segments=[dict(start=e['start_sample']/16000,end=e['end_sample']/16000,speaker=e['speaker_id']) for e in eligible])
    pp=work/'enrollment.json';save(pp,prior)
    child=work/'enrollment'
    args=[sys.executable,'-m','baselines.mca_dcf_ds.kaldi_features','--dataset','notsofar','--session',sid,'--recording',rec['recording'],
          '--prior',str(pp),'--output',str(child),'--fbank-frame-shift-ms','10','--allow-pcm16-cache']
    with (target/'enrollment.log').open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
    meta=json.loads((child/'metadata.json').read_text());speakers=meta['speakers']
    if set(speakers)!=set(usable):raise ValueError('Unenrolled training speaker')
    with np.load(child/'features.npz') as z:emb=z['ivectors'].copy()
    labels=np.zeros((len(speakers),len(fbank)),np.float32)
    for e in recipe['events']:
        src=source_by_id[e['segment_id']]
        start=e['offset_sample']//160
        end=start+(src['end_sample']-src['start_sample'])//160
        labels[speakers.index(e['speaker_id']),start:end]=1
    if np.any(labels.sum(1)==0):raise ValueError('Empty enrolled training identity')
    if not np.isfinite(fbank).all() or emb.shape!=(len(usable),100):raise ValueError('Invalid native training features')
    p=target/'features.npz';np.savez_compressed(p,fbank=fbank,ivectors=emb,initial_activity=labels)
    save(target/'recipe.json',dict(pool=pool,recipe=recipe,missing_exclusive=sorted(set(speech)-set(usable)),shortfall=short,enrollment=prior))
    save(target/'commands.json',dict(enrollment=json.loads((child/'commands.json').read_text()),fbank=commands))
    save(target/'complete.json',dict(session=sid,split=session['split'],recording=rec['recording'],speakers=speakers,
        frames=len(fbank),windows=len(training_starts(len(fbank))),channels=rec['channel_order'],sha256_by_channel=list(map(digest,rec['audio_paths'])),
        synthetic_seconds=len(mono)/16000,uncropped_seven_channel_float_sha256=source_hash,common_gain=gain,scored_reference_sha256=session['annotation_sha256'],
        commands_sha256=digest(target/'commands.json'),recipe_sha256=digest(target/'recipe.json'),features_sha256=digest(p)))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--first',action='store_true')
    first=ap.parse_args().first
    cfg=json.loads(CFG.read_text())
    data=sorted((s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split'] in ('train','dev')),key=lambda s:(s['split']!='train',s['session']))
    groups={k:{s['leakage_group'] for s in data if s['split']==k} for k in ('train','dev')}
    if len(groups['train'])!=72 or len(groups['dev'])!=36 or groups['train']&groups['dev']:raise ValueError('Wrong teacher train/dev cohort')
    OUT.mkdir(exist_ok=True);p=OUT/'protocol.json'
    protocol=dict(config_sha256=digest(CFG),manifest_sha256=digest(MANIFEST),module_sha256=digest(__file__),
        native={s:digest(s) for s in ['baselines/mca_dcf_ds/kaldi_features.py','baselines/mca_dcf_ds/adaptation_data.py','baselines/mca_dcf_ds/adaptation_session_features.py','vendor/jsalt_original/tools/gen_mixspec_mtg.py']})
    if p.exists() and json.loads(p.read_text())!=protocol:raise ValueError('Changed registered teacher protocol')
    save(p,protocol);proof={}
    for idx,s in enumerate(data[:1] if first else data):
        d=OUT/s['split']/s['session'];d.mkdir(parents=True,exist_ok=True)
        if not (d/'complete.json').is_file():
            with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='mca_teacher_') as tmp:prepare(s,idx,cfg,Path(tmp),d)
        z=json.loads((d/'complete.json').read_text())
        if digest(d/'features.npz')!=z['features_sha256'] or digest(d/'recipe.json')!=z['recipe_sha256']:raise ValueError('Corrupt native teacher input')
        proof[s['split']+'/'+s['session']]=digest(d/'complete.json')
        print(idx+1,len(data),s['session'],z['windows'],flush=True)
    save(OUT/('first_scene.json' if first else 'completion.json'),dict(conditions=len(proof),receipts=proof,protocol_sha256=digest(p)))

if __name__=='__main__':main()
