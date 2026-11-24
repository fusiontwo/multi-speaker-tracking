"""Render Eq. 14 on the challenge arrays from their estimated Eq. 13 sample intervals."""
import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import random
import time

import numpy as np
import soundfile as sf
from baselines.mca_dcf_ds.adaptation_data import SCHEDULER,array_hash,candidates,load_scheduler,render,sample_pool,schedule
from evaluation.intervals import by_speaker,activity_segments
from evaluation.io import digest,read_jsonl
from experiments.mca_synthesis_analysis import quality,CATEGORIES
from scripts.notsofar_challenge_roster import MANIFEST
from scripts.serial_experiments import save

M=Path('results/metrics')
SP=M/'notsofar_challenge_nsd_spatial'
SC=M/'notsofar_challenge_sc_nsd'
OUT=M/'notsofar_device_adaptation'
CFG=Path('configs/mca_adaptation_synthesis.json')


def read(p):return json.loads(p.read_text())


def physical_pool(rec,selected):
    if len(rec['audio_paths'])!=7 or rec['sample_rate']!=16000 or not rec.get('synchronization_evidence'):
        raise ValueError('Expected synchronized seven-microphone source')
    with ExitStack() as stack:
        files=[stack.enter_context(sf.SoundFile(p)) for p in rec['audio_paths']]
        if len({(f.frames,f.channels,f.samplerate,f.subtype) for f in files})!=1 or files[0].channels!=1 or files[0].subtype!='PCM_16':
            raise ValueError('Mismatched sample clock or encoding')
        bank={}
        for row in selected:
            a,b=row['start_sample'],row['end_sample']
            if not 0<=a<b<=files[0].frames:raise ValueError('Invalid source interval')
            samples=[]
            for f in files:
                f.seek(a);samples.append(f.read(b-a,dtype='float32'))
            bank[row['segment_id']]=np.stack(samples,axis=1)
    return bank


def make(key,session,source_hash,seed,*,output_root=OUT,spatial_root=SP):
    split=session['split'];sid,device=key.split('/')
    folder=output_root/split/key/'synthesis';folder.mkdir(parents=True,exist_ok=True)
    spatial=spatial_root/split/key;front=SC/split/key;completed=folder/'complete.json'
    rec=next(r for r in session['recordings'] if r['recording']==device)
    parent=read(spatial/'complete.json');input_record=read(spatial/'input.json')
    if digest(spatial/'complete.json')!=source_hash or digest(spatial/'activity.npz')!=parent['files']['activity.npz']:
        raise ValueError('Changed native SI-SSD output')
    sha=[digest(p) for p in rec['audio_paths']]
    if sha!=input_record['ordered_hashes']:raise ValueError('Changed physical audio')
    prov=dict(spatial=source_hash,channels=sha,seed=seed,settings=digest(CFG),driver=digest(__file__),
              scheduler=digest(SCHEDULER))
    if completed.is_file():
        result=read(completed)
        if result['inputs']!=prov or any(digest(folder/p)!=h for p,h in result['files'].items()):raise ValueError('Changed synthesis')
        return result
    cfg=read(CFG);speakers=read(front/'frontend_metadata.json')['speakers']
    with np.load(spatial/'activity.npz') as z:
        indexed=candidates(z['boundaries_samples'],z['clean_activity'],speakers)
    selected,short=sample_pool(indexed,speakers,cfg['segments_per_speaker'],random.Random(seed))
    represented=sorted({r['speaker_id'] for r in selected})
    bank=physical_pool(rec,selected)
    for r in selected:r['waveform_sha256']=array_hash(bank[r['segment_id']])
    save(folder/'pool.json',dict(pool=selected,estimated_speakers=speakers,shortage=short))
    # Use the actual single-identity pool as well. Its generated labels cannot encode multi-speaker overlap.
    total=usable=windows=count=fit=clipped=0;elapsed=time.perf_counter();timer=load_scheduler()
    recipes=folder/'recipes.jsonl.gz';measures=folder/'rendered.jsonl.gz'
    with gzip.open(recipes,'wt') as targets,gzip.open(measures,'wt') as measurements:
        while len(selected)>=2 and total<cfg['target_seconds_per_recording']*16000:
            r=schedule(selected,16000,seed+count+1,cfg['target_overlap_ratio'],cfg['silence_probability'],cfg['silence_duration'],timer)
            r.update(mixture_id=count,seed=seed+count+1)
            x=render(r,bank);n=len(x)
            if n<=0 or x.shape!=(r['length_samples'],7) or not np.isfinite(x).all():raise ValueError('Invalid rendered array')
            if not count:
                bounds=np.linspace(0,n,4,dtype=int)
                if not np.array_equal(x,np.concatenate([render(r,bank,int(a),int(b)) for a,b in zip(bounds,bounds[1:])])):raise ValueError('Subrange parity failed')
                sf.write(folder/'first_mixture.wav',x,16000,subtype='FLOAT')
            frames=max(0,1+(n-400)//160)
            outside=bool(x[:,0].min() < -1. or x[:,0].max()>32767/32768)
            eligible=frames>=800 and not outside
            if eligible:
                from baselines.mca_dcf_ds.adaptation_corpus import training_starts
                usable+=n;fit+=1;windows+=len(training_starts(frames))
            clipped+=outside
            print(json.dumps(r),file=targets)
            print(json.dumps(dict(mixture_id=count,samples=n,waveform_sha256=array_hash(x),native_frames=frames,
                                  fits_native_training=eligible,ref_channel_outside_pcm16=outside)),file=measurements)
            total+=n;count+=1
    # The following independent reference audit occurs after the entire recipe and waveform ledger is closed.
    pieces=activity_segments(by_speaker(session['utterances'],session['uem']),session['uem'])
    mapping=read(front/'metrics.json')['SC_initialized_NSD']['mapping'];ends=[p[1] for p in pieces]
    audited=[dict(**r,**quality(r,pieces,ends,mapping)) for r in selected]
    save(folder/'pool_reference_audit.json',dict(rows=audited,identity='Scoring permutation frozen on channel-zero NSD'))
    files=['pool.json','pool_reference_audit.json',recipes.name,measures.name]+(['first_mixture.wav'] if count else [])
    result=dict(session=sid,device=device,inputs=prov,candidates=len(indexed),pool_segments=len(selected),represented_speakers=represented,
        estimated_speakers=speakers,mixtures=count,rendered_seconds=total/16000,eligible_native_mixtures=fit,
        eligible_seconds=usable/16000,eligible_windows=windows,pcm16_out_of_range=clipped,
        pool_reference_seconds={k:sum(r[k] for r in audited) for k in CATEGORIES},
        synthesis_seconds=time.perf_counter()-elapsed,files={p:digest(folder/p) for p in files})
    save(completed,result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--split',required=True,choices=['dev','test']);p.add_argument('--first-pair',action='store_true');a=p.parse_args()
    cohort='scores_first_pair' if a.first_pair else 'scores'
    inputs=read(SP/a.split/cohort/'summary.json')['receipts']
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']==a.split}
    rows=[];receipts={}
    for i,key in enumerate(sorted(inputs)):
        r=make(key,sessions[key.split('/')[0]],inputs[key]['activity'],2026+1000000*(i+(1 if a.split=='dev' else 3)))
        rows.append({k:v for k,v in r.items() if k not in ('inputs','files')})
        receipts[key]=digest(OUT/a.split/key/'synthesis/complete.json')
        print(key,r['mixtures'],r['eligible_windows'],flush=True)
    out=OUT/a.split/cohort;out.mkdir(parents=True,exist_ok=True)
    save(out/'synthesis.json',dict(rows=rows,receipts=receipts,meetings=len({r['session'] for r in rows}),
        scope='Original physical arrays and estimated activity on the official challenge. Four hours of seven-channel Eq.14 waveforms per device with sufficient segment support. The fixed pool and timing distribution are reconstruction choices. Short mixtures remain in the synthesis ledger. Only complete 800-frame native NSD windows are eligible for the current optimizer. Raw single-identity pseudo-label pools are retained.'))


if __name__=='__main__':main()
