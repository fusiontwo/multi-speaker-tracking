"""Measure completed official-length spatial trials from both installations without rerunning separation."""
import hashlib
import json
from pathlib import Path
from collections import Counter
from statistics import mean, median
import math
import sys

base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial_benchmark import ROOT, TABLES, restored_roster, trial_seed, verified

def profile_steps(file, data):
    raw=file.read_bytes()
    profile=json.loads(raw)
    assert all(profile[k]==data[k] for k in ('steps','seed','mixture_sha256','estimates_sha256'))
    stream,host=profile['cuda_stream_ms'],profile['host_ms']
    assert len(stream)==len(host)==data['steps']==400
    assert all(math.isfinite(v) and v>=0 for v in stream+host)
    telemetry=profile['gpu_samples']
    assert telemetry and all(0<=r['utilization_percent']<=100 for r in telemetry)
    boundaries=(0,1,data['initialized_filter_steps'],data['ref_guidance_steps'],data['steps']-1,data['steps'])
    blocks=[]
    for start,end in zip(boundaries[:-1],boundaries[1:],strict=True):
        blocks.append(dict(start=start,stop_exclusive=end,stream_median_ms=median(stream[start:end]),
                           host_median_ms=median(host[start:end]),stream_total_ms=sum(stream[start:end])))
    return dict(file=str(file.relative_to(ROOT)),sha256=hashlib.sha256(raw).hexdigest(),
                scope=profile['scope'],intervals=blocks,stream_seconds=sum(stream)/1000,
                host_seconds=sum(host)/1000,telemetry_samples=len(telemetry),
                utilization_percent=sorted((min(r['utilization_percent'] for r in telemetry),
                                            max(r['utilization_percent'] for r in telemetry))),
                board_memory_MiB=[min(r['board_memory_MiB'] for r in telemetry),max(r['board_memory_MiB'] for r in telemetry)])

rows=[]
for table,(speakers,channels) in TABLES.items():
    roster=restored_roster(speakers)
    for role in ('primary','independent'):
        folder=ROOT/'outputs'/f'arraydps-table{table}-{role}'
        receipts=[]
        for file in sorted(folder.glob('[0-9][0-9][0-9][0-9]/trial[0-4]/recordings.json')):
            index=int(file.parent.parent.name)
            trial=int(file.parent.name[-1])
            seed=trial_seed(speakers,channels,index,trial,role=='independent')
            data=json.loads(file.read_bytes())
            assert data['seed']==seed and data['device']=='cuda'
            verified(file.parent,roster[index],channels,seed,json.loads((folder/'protocol.json').read_bytes()))
            receipts.append(dict(index=index,trial=trial,seed=seed,seconds=data['inference_seconds'],
                      peak_MiB=data['peak_cuda_allocated']/2**20,sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
            profile=file.with_name('step-profile.json')
            if profile.is_file():
                receipts[-1]['step_profile']=profile_steps(profile,data)
        seconds=[r['seconds'] for r in receipts]
        complete=sum(n==5 for n in Counter(r['index'] for r in receipts).values())
        rows.append(dict(table=table,environment=role,complete_five_draw_mixtures=complete,completed_trials=len(receipts),
                         mean_seconds_per_trial=mean(seconds) if seconds else None,median_seconds_per_trial=median(seconds) if seconds else None,
                         five_draw_mixtures_per_inference_hour=720/mean(seconds) if seconds else None,
                         observed_inference_hours=sum(seconds)/3600,peak_allocated_MiB=max((r['peak_MiB'] for r in receipts),default=None),
                         receipts=receipts))
dest=base/'evidence/inputs/arraydps-both-environment-cost.json'
dest.write_text(json.dumps(rows,indent=2)+'\n')
for row in rows: print(row['table'],row['environment'],row['completed_trials'],row['complete_five_draw_mixtures'],row['observed_inference_hours'])
