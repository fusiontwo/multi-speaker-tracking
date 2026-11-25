"""Repeat the five raw-audio trials in an independent install when a complete table policy matches."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
OUT = ROOT/'outputs'

parser = argparse.ArgumentParser()
parser.add_argument('--table', type=int, choices=(2,4,5,7), required=True)
parser.add_argument('--wait', action='store_true')
args = parser.parse_args()
table = args.table
primary = OUT/f'arraydps-table{table}-primary'
scores = OUT/f'arraydps-table{table}-scores'
while not (scores/'summary.json').exists() or not (primary/'completed.json').exists():
    if not args.wait:
        raise FileNotFoundError('Complete first-run inference and score required')
    time.sleep(45)
summary = json.loads((scores/'summary.json').read_text())
assert summary['full'] and summary['files']==3000 and summary['mode']=='five trials'
assert summary['inference_protocol_sha256']==hashlib.sha256((primary/'protocol.json').read_bytes()).hexdigest()
assert summary['inference_protocol']==json.loads((primary/'completed.json').read_text())
assert summary['inference_protocol']['table']==table and not summary['inference_protocol']['independent']
speakers = summary['speakers']
checks = {}
with (BASE/'evidence/results.csv').open() as stream:
    for row in csv.DictReader(stream):
        condition = row['condition']
        if row['model']!='arraydps' or not condition.startswith(f'Table {table},'):
            continue
        metric = row['metric']
        base_metric = metric.removesuffix('_within_mix_std')
        if metric!=base_metric:
            key = 'mean_within_mixture_std'
        elif 'A-Max' in condition:
            key = 'oracle_max'
        elif 'A-ML' in condition:
            key = 'maximum_likelihood'
        else:
            key = 'mean'
        target = float(row['published'])
        value = summary[base_metric][key]
        tol = .10 if base_metric.endswith('_dB') else .01
        checks.setdefault(condition,[]).append(abs(target-value)<=tol)
assert sorted(map(len,checks.values()))==[4,4,8]
passing = [policy for policy,results in checks.items() if all(results)]
print('First-run policies matching all numeric targets',passing,flush=True)
if not passing:
    raise SystemExit(0)
repeat = OUT/f'arraydps-table{table}-independent'
score = OUT/f'arraydps-table{table}-independent-scores'
py = ROOT/'env/arraydps-independent/bin/python'
assert str(py)!=summary['inference_protocol']['executable']
assert (ROOT/'logs/arraydps-independent.freeze').read_bytes()==(ROOT/'logs/arraydps-gpu.freeze').read_bytes()
env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
with (ROOT/f'arraydps-table{table}-repeat.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if not (repeat/'completed.json').is_file():
        subprocess.run([py,BASE/'recipes/arraydps_spatial_benchmark.py','--table',str(table),'--python',py,
                        '--output',repeat,'--independent'],env=env,check=True)
    if not (score/'summary.json').is_file():
        subprocess.run([py,BASE/'recipes/arraydps_spatial_score.py','--speakers',str(speakers),
                        '--trials',repeat,'--output',score],env=env,check=True)
