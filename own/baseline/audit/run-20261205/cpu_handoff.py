"""Yield the exclusive CPU lease between complete meetings when disk space is tight."""
from datetime import datetime
from pathlib import Path
import json
import os
import shutil
import subprocess
import time

root = Path.cwd()
here = root / 'audit/run-20261205'
source = root / 'audit/completion-20261203'
out = root / 'audit/diarizen-v2-followup/full-meeting'
reg = json.loads((out / 'preregistration.json').read_bytes())
order = reg['run_order']
frames = {r['uri']: r['frames'] for r in reg['rows']}
full = source / 'community/august-full.json'
cutoff = datetime.fromisoformat('2026-12-05T11:50:00+09:00').timestamp()

def event(reason, **fields):
    with (here / 'cpu-handoff.jsonl').open('a') as stream:
        print(json.dumps(dict(time=time.time(), action=reason, **fields)), file=stream)

def size(path):
    return sum(p.stat().st_blocks*512 for p in path.rglob('*') if p.is_file())

def execute(*args):
    subprocess.run(args, check=True)

def wait_for(condition):
    while time.time() < cutoff-25:
        if condition():
            return True
        time.sleep(2)
    return False

if not wait_for(lambda: (out / order[12] / 'stages.json').exists()):
    raise SystemExit
uid = order[12]
side = out / uid / 'comparison'
attempt = json.loads((side / 'inference.json').read_bytes())['attempt']
observed = size(side / attempt) + size(side / 'batch-cache')
for new in order[13:]:
    if full.exists():
        break
    headroom = shutil.disk_usage(out).free - 43_500_000_000
    required = 2 * observed * frames[new] / frames[uid]
    if headroom < required:
        execute('systemctl','--user','stop','baseline-dec05-c1.service')
        event('yield-to-c2', next_meeting=new, measured_side_bytes=observed,
              expected_pair_bytes=int(required), disk_headroom=headroom)
        break
    if not wait_for(lambda: (out / new / 'stages.json').exists() or full.exists()):
        raise SystemExit
if not wait_for(full.is_file):
    raise SystemExit
execute('bash', str(here / 'resume.sh'), 'c2score')
if not wait_for(lambda: (source / 'community/august-score.json').exists() or
                subprocess.run(['systemctl','--user','is-active','--quiet','baseline-dec05-c2score.service']).returncode != 0):
    raise SystemExit
if time.time() < cutoff-25 and not (out/'complete.json').exists() and subprocess.run(
    ['systemctl','--user','is-active','--quiet','baseline-dec05-c1.service']).returncode != 0:
    execute('bash',str(here/'resume.sh'),'c1')
    event('resume-c1')
