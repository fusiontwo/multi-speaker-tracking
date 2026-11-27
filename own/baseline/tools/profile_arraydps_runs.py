"""Measure completed official-length spatial trials from both installations without rerunning separation."""
import hashlib
import json
from pathlib import Path
from collections import Counter
from statistics import mean, median
import sys

base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial_benchmark import ROOT, TABLES, restored_roster, trial_seed, verified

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
            verified(file.parent,roster[index],channels,seed)
            receipts.append(dict(index=index,trial=trial,seed=seed,seconds=data['inference_seconds'],
                      peak_MiB=data['peak_cuda_allocated']/2**20,sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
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
