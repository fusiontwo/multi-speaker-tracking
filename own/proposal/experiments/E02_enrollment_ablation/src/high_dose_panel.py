"""Run all registered counts on a label-blind six-target external language panel."""
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[3]
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
dst=Path(__file__).resolve().parents[1]/'results'/rid/'external'
model='4b-control'
with (dst/'language_requests.json').open() as f:rows=json.load(f)
groups={}
for r in rows:
    groups.setdefault(r['meeting_id'],set()).add(r['utterance_id'])
rank=lambda value:hashlib.sha256(('high dose external 20261203 '+str(value)).encode()).digest()
sample={m:sorted(items,key=lambda u:rank((m,u)))[:2] for m,items in groups.items()}
assert len(sample)==3 and all(len(u)==2 for u in sample.values())
keys=[(r['condition'],r['meeting_id'],r['utterance_id']) for r in rows
      if r['utterance_id'] in sample[r['meeting_id']] and r['condition'].endswith(('seed7','seed19'))]
# Each complete target includes every amount, independent of speaker and outcome.
keys.sort(key=lambda key:(rank(key[1:]),rank(key)))
assert len(keys)==len(set(keys))==72
plan=dst/'high_dose_panel_keys.json'
if plan.exists():
    assert json.loads(plan.read_text())==[list(k) for k in keys]
else:
    tmp=plan.with_suffix('.partial');tmp.write_text(json.dumps(keys,indent=2)+'\n');tmp.replace(plan)
finite='--finite' in sys.argv
if finite:
    keys=[key for key in keys if '-all-' not in key[0]]
    assert len(keys)==60
    plan=dst/'finite_dose_panel_keys.json'
    tmp=plan.with_suffix('.partial');tmp.write_text(json.dumps(keys,indent=2)+'\n');tmp.replace(plan)
if '--prepare' in sys.argv:raise SystemExit(0)
subprocess.run([sys.executable,str(root/'common/evaluation/language_batch.py'),'2','--model',model,'--threads','2','--keys-file',str(plan),'--request-timeout','1200'],check=True)
with sqlite3.connect(root/'runs'/rid/'checkpoints'/('batch_'+model+'.sqlite')) as db:
    done=set(db.execute('select condition,meeting,utterance from jobs where experiment=2'))
if set(keys)<=done:
    mark=dst/('finite_dose_4b_ready.json' if finite else 'high_dose_4b_ready.json');tmp=mark.with_suffix('.partial')
    tmp.write_text(json.dumps(dict(decisions=len(keys),targets=6,meetings=3,seeds=[7,19],selection='two lowest SHA-256 per meeting, before reading any outcome'))+'\n');tmp.replace(mark)
