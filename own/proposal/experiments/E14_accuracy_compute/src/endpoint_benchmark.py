"""Time complete local paths on the same waveform, evaluating only the models each gate requests."""
import csv
import hashlib
import json
import os
import resource
import time
from pathlib import Path
from statistics import median

import numpy as np
from scipy.special import softmax
from common.data_adapters.audio_features import ROOT, Voice, distance, load, notsofar, unit

dst=Path(__file__).resolve().parents[1]/'results'/os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
cfg=json.loads((dst/'endpoint_config.json').read_text())
centroids=json.loads((ROOT/'acoustic-only/results/enrollment.json').read_text())
angles=json.loads((ROOT/'spatial-only/results/enrollment.json').read_text())
with (ROOT/'manifests/S/evaluation.csv').open() as f:
    views=list(csv.DictReader(f))
folder=dst/'endpoint_traces';folder.mkdir(exist_ok=True)
started=time.monotonic();net=Voice();array=notsofar()
model_load=time.monotonic()-started

def one(r,policy,roster,voice,space):
    start=time.perf_counter_ns();cpu=time.process_time_ns()
    paths=[ROOT/'data'/p for p in json.loads(r['channels'])]
    use_voice=policy in ('voice','uniform','margin') or (policy=='duration' and float(r['duration'])>cfg['duration_threshold'])
    use_space=policy in ('spatial','uniform') or (policy=='duration' and not use_voice)
    io=0;decision=0;count=0
    def waveform(channels):
        nonlocal io,count
        t=time.perf_counter_ns()
        x=load(channels,r['start_time'],r['end_time'])
        io+=time.perf_counter_ns()-t;count+=len(channels)
        return x
    x=waveform(paths if use_space else paths[:1])
    if use_voice:
        embedding=net(x[:,0])
        cosine=voice@embedding
        if policy=='margin':
            t=time.perf_counter_ns();top=np.sort(cosine)[-2:]
            use_space=top[1]-top[0]<cfg['margin_threshold']
            decision+=time.perf_counter_ns()-t
            if use_space:x=np.column_stack([x,waveform(paths[1:])])
    if use_space:
        theta=array(x)
        angular=distance(theta,space)
    t=time.perf_counter_ns()
    if use_space and use_voice:
        idx=(softmax(cosine/cfg['voice_temp'])+softmax(-angular/cfg['spatial_temp'])).argmax()
    elif use_voice:idx=cosine.argmax()
    else:idx=angular.argmin()
    label=roster[idx];decision+=time.perf_counter_ns()-t
    wall=time.perf_counter_ns()-start;elapsed_cpu=time.process_time_ns()-cpu
    return dict(prediction=label,voice=int(use_voice),spatial=int(use_space),channels_read=count,
                wall_ms=wall/1e6,cpu_ms=elapsed_cpu/1e6,io_ms=io/1e6,decision_ms=decision/1e6)

for mid in sorted(cfg['official_eval_meetings']):
    target=folder/(mid+'.csv')
    if target.exists():continue
    rows=[r for r in views if r['meeting_id']==mid];assert rows
    roster=sorted(centroids[mid]);assert roster==sorted(angles[mid])
    voice=np.stack([unit(np.array(centroids[mid][s]['centroid'],dtype=np.float32)) for s in roster])
    space=np.array([angles[mid][s]['representative_deg'] for s in roster])
    for _ in range(3):one(rows[0],'uniform',roster,voice,space)
    results=[]
    for row in rows:
        by_policy={name:[] for name in cfg['policies']}
        for rep in range(3):
            def order(name):
                return hashlib.sha256(f"{mid}/{row['utterance_id']}/{rep}/{name}".encode()).digest()
            for policy in sorted(by_policy,key=order):
                by_policy[policy].append(one(row,policy,roster,voice,space))
        for policy,runs in by_policy.items():
            record=dict(meeting_id=mid,utterance_id=row['utterance_id'],policy=policy)
            for field in ('prediction','voice','spatial','channels_read'):
                assert all(v[field]==runs[0][field] for v in runs)
                record[field]=runs[0][field]
            for field in ('wall_ms','cpu_ms','io_ms','decision_ms'):
                record[field]=median(v[field] for v in runs)
                record[field+'_repeats']=json.dumps([v[field] for v in runs])
            results.append(record)
    temp=target.with_suffix('.partial')
    with temp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    temp.replace(target);print(mid,len(rows),flush=True)
temp=dst/'endpoint_benchmark_ready.partial'
temp.write_text(json.dumps(dict(meetings=len(list(folder.glob('*.csv'))),repeats=3,randomized_order='SHA-256 of meeting, target, repetition, policy',
                               own_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               model_load_s_last_process=model_load,device='CPU only',gpu_memory_bytes=0,
                               cost='three warmed full policy runs with per-target median; memory peak is for the shared process. No GPU calls.'))+'\n')
temp.replace(dst/'endpoint_benchmark_ready.json')
