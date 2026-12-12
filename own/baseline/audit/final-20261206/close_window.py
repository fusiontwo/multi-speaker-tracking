"""Close this window's live leases, including any CPU service waiting for an automatic retry."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import statistics
import time

here=Path(__file__).resolve().parent
cutoff=datetime.fromisoformat('2026-12-07T04:05:11+09:00').timestamp()
if time.time()<cutoff:raise SystemExit('The save interval has not started')
units=['baseline-final-'+name+'.service' for name in ('dispatch','community','diarizen','panels','proctimes','observe')]
units+=['baseline-dec05-'+name+'.service' for name in ('spx6','spgate6','phase6','pfix6','pgate6','prot6','gemma6','tail6','nemo6','stft6','dix6','c1','c2','fixed-shared-objective')]
units.extend(['baseline-final-c1-store.timer','baseline-final-c1-store.service'])
live=[]
for unit in units:
    state=subprocess.run(['systemctl','--user','show',unit,'--property=ActiveState','--value'],text=True,capture_output=True).stdout.strip()
    if state in ('active','activating','reloading','deactivating'):live.append(unit)
# No new side or meeting can enter the native worker after cutoff. Permit only
# the already-running comparison side to finish its terminal embedding batches
# and commit its RTTM, DER and stage receipts during the first four save minutes.
c1='baseline-dec05-c1.service'
target=here.parent/'diarizen-v2-followup/full-meeting/M_R003S04C01'
progress=max((target/'comparison').glob('attempt-*/progress.json'),key=lambda p:p.stat().st_mtime,default=None)
r=json.loads(progress.read_bytes()) if progress else {}
times=[p.stat().st_mtime for p in sorted((target/'comparison/batch-cache').glob('emb-*.json'))[-16:]]
deltas=[b-a for a,b in zip(times,times[1:]) if b>a]
estimate=(r.get('total_batches',1000)-r.get('completed_batches',0))*(statistics.median(deltas) if deltas else 7.)+8
near_end=(r.get('stage') in ('clustering','inference complete') or
          (r.get('stage')=='embeddings' and estimate<240))
drain=c1 in live and near_end and (target/'release/score.json').is_file() and not (target/'stages.json').exists()
if drain:live.remove(c1)
if live:subprocess.run(['systemctl','--user','stop',*live],check=True)
if drain:
    while time.time()<cutoff+240:
        if subprocess.run(['systemctl','--user','is-active','--quiet',c1]).returncode:break
        time.sleep(1)
    subprocess.run(['systemctl','--user','stop',c1],capture_output=True)
(here/'closed.json').write_text(json.dumps(dict(at=time.time(),units=live,admissions_closed_at=cutoff,
    existing_c1_finish=drain,estimated_c1_finish_seconds=estimate,at_cutoff=r,stage_receipt=(target/'stages.json').is_file())))

# Rehydrate the pre-window RAM cache once the training and inference leases have ended.
restore_by=cutoff+380
try:
    subprocess.run(['/usr/bin/python3','-IB',str(here/'audio_cache.py'),'restore'],
        env={**os.environ,'BASELINE_RESTORE_BY':str(restore_by)},check=True,timeout=max(1,restore_by-time.time()))
except subprocess.TimeoutExpired:
    with (here/'audio-cache.jsonl').open('a') as receipt:
        print(json.dumps(dict(op='restore_deferred',reason='final reporting cutoff',at=time.time())),file=receipt)
