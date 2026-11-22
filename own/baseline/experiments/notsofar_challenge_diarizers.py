"""Evaluate four frozen local diarizers on both organizer-selected physical arrays per meeting."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import time

import torch
from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.intervals import merge
from evaluation.io import digest,load_audio,read_jsonl
from evaluation.metrics import diarization
from evaluation.records import attach_prediction
from experiments.beyond_der_ami_analysis import nist_score
from scripts.notsofar_challenge_roster import MANIFEST,OUT
from scripts.serial_experiments import save

PROFILES=('baseline','hybrid_alpha1','hybrid_alpha2','eda_baseline')


def official_reference(s,work):
    ref=work/'reference.rttm'
    groups=defaultdict(list)
    for u in s['utterances']:
        groups[u['speaker']].append((u['start'],u['end']))
    with ref.open('w') as stream:
        for i,spans in enumerate(groups.values()):
            for a,b in merge(spans):
                stream.write(f'SPEAKER input 1 {a:.9f} {b-a:.9f} <NA> <NA> spk_{i} <NA> <NA>\n')
    uem=work/'score.uem'
    uem.write_text(''.join(f'input 1 {a:.9f} {b:.9f}\n' for a,b in s['uem']))
    return ref,uem


def main():
    roster=json.loads((OUT/'roster.json').read_text())
    source=json.loads((OUT/'roster_complete.json').read_text())
    if source['roster_sha256']!=digest(OUT/'roster.json') or source['manifest_sha256']!=digest(MANIFEST):
        raise ValueError('Challenge roster identity changed')
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']=='test'}
    groups={sessions[r['session']]['leakage_group'] for r in roster}
    weights={name:Path(f'checkpoints/beyond_der_local_{name}/averaged.pt') for name in PROFILES}
    plan=json.loads(Path('configs/beyond_der_local_evaluation.json').read_text())
    protocol=dict(roster_sha256=source['roster_sha256'],checkpoints={k:digest(p) for k,p in weights.items()},
        thresholds=plan['thresholds'],seed=plan['seed'],code_sha256=digest(__file__),scorer_sha256=digest('vendor/dscore/scorelib/md-eval-22.pl'),
        conditions='Both physical devices from CHiME-8 eval-small, canonical local seven-channel mean for the mono diarizer. Full recorded input and original annotations. Local 150-epoch models; corpus-transfer diagnostic. Two devices per meeting share speech and references. Zero DER collar, overlap included. Each device uses its own maximum-overlap mapping. Coverage below 5% is a miss. EDA uses the same meeting seed on both devices.')
    p=OUT/'model_protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:raise ValueError('Native inference configuration changed')
    save(p,protocol)
    torch.set_num_threads(3)
    torch.manual_seed(plan['seed'])
    models={}
    frontend=None
    for name,path in weights.items():
        model,front,ck=load_checkpoint(path,'cuda')
        if len(ck['averaging'])!=10 or groups.intersection(ck['training_provenance']['train_groups']+ck['training_provenance']['dev_groups']):
            raise ValueError('Checkpoint selection or cohort leakage')
        if frontend is not None and front!=frontend:raise ValueError('Different registered feature configuration')
        models[name]=model
        frontend=front
    completed={}
    for r in roster:
        sid,device=r['session'],r['recording']
        dst=OUT/'predictions'/sid/device;dst.mkdir(exist_ok=True,parents=True)
        seal=dst/'complete.json'
        if not seal.exists():
            s=sessions[sid];rec=next(q for q in s['recordings'] if q['recording']==device)
            if list(map(digest,rec['audio_paths']))!=r['input_sha256']:raise ValueError('Source multichannel recording changed')
            begin=time.perf_counter()
            wav,rate=load_audio(rec)
            x=features(wav,rate,frontend).to('cuda')
            torch.cuda.synchronize()
            ft=time.perf_counter()-begin
            secs=len(wav)/rate
            del wav
            measure={};profiles={}
            with tempfile.TemporaryDirectory() as tmp,gzip.open(dst/'utterances.tmp','wt',compresslevel=4) as stream:
                work=Path(tmp);ref,uem=official_reference(s,work)
                for name,model in models.items():
                    generator=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f"{plan['seed']}|notsofar|{sid}".encode()).digest()[:8],'little'))
                    torch.cuda.reset_peak_memory_stats()
                    begin=time.perf_counter()
                    with torch.inference_mode():
                        out=model(x[None],generator=generator)
                        n,seg=decode_segments(out,secs,frontend.frame_shift/1000,plan['thresholds']['activity'],plan['thresholds']['existence'])
                    torch.cuda.synchronize();dt=time.perf_counter()-begin
                    pred=dict(segments=seg,estimated_count=n,existence_probabilities=out['existence_logits'][0].sigmoid().tolist())
                    m=diarization(s['utterances'],seg,s['uem'],0.,False)
                    independent=nist_score('input',pred,ref,uem,work)
                    delta=max(abs(m[k]-val) for k,val in independent.items())
                    if delta>.005001:raise ValueError('Independent DER numerator mismatch')
                    measure[name]=dict(**m,first_stop_count=n,nist=independent,max_nist_difference_s=delta,model_decode_seconds=dt,
                        shared_features_seconds=ft,audio_seconds=secs,peak_torch_allocated_bytes=torch.cuda.max_memory_allocated())
                    profiles[name]=pred
                    for row in attach_prediction(s,device,name,seg,m,plan['thresholds']['utterance_miss']):
                        row.update(channel_subset=list(range(7)),runtime=ft+dt,compute_cost=None,runtime_scope='shared features plus this model forward/decode, whole physical recording')
                        stream.write(json.dumps(row,allow_nan=False)+'\n')
            (dst/'utterances.tmp').replace(dst/'utterances.jsonl.gz')
            save(dst/'profiles.json',profiles);save(dst/'metrics.json',measure)
            save(seal,dict(session=sid,device=device,protocol_sha256=digest(p),files={k:digest(dst/k) for k in ('profiles.json','metrics.json','utterances.jsonl.gz')}))
        obj=json.loads(seal.read_text())
        if obj['protocol_sha256']!=digest(p) or any(digest(dst/k)!=v for k,v in obj['files'].items()):
            raise ValueError('Invalid device predictions')
        completed[f'{sid}/{device}']=digest(seal)
        print(sid,device,len(completed),flush=True)
    if len(completed)!=160:raise ValueError('Incomplete paired devices')
    save(OUT/'diarization_complete.json',dict(recordings=len(completed),conditions=len(PROFILES)*len(completed),
        roster_sha256=source['roster_sha256'],protocol_sha256=digest(p),devices=completed))

if __name__=='__main__':main()
