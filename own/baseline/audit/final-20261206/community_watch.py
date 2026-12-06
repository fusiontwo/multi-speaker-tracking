"""Use open CPU windows for only the residual MSDWild recordings with changed scores."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'completion-20261203/dicow/recovery'))
import boot_guard
sys.path.insert(0,str(HERE))
from cpu_turn import next_worker
end=datetime.fromisoformat('2026-12-07T04:05:11+09:00')
base=HERE.parents[1]/'.artifacts/outputs'
aug=base/'community-published-msdwild-20261203/august'
old=base/'community-benchmark-msdwild/native-details'
known=set(json.loads((HERE.parent/'completion-20261203/community/assignment.json').read_bytes())['rows'])
fields=['missed detection','false alarm','confusion']
candidates=set()
for p in old.glob('*.json'):
    a,b=[json.loads(x.read_bytes())['components'] for x in (p,aug/p.name)]
    if abs(sum(a[k]-b[k] for k in fields))>1e-6:candidates.add(p.stem)
def active(unit):
    return subprocess.run(['systemctl','--user','is-active','--quiet','baseline-dec05-'+unit]).returncode==0
begin=time.time()
while time.time()<end.timestamp()-30:
    if (candidates-known)<={p.stem for p in (HERE/'community').glob('*.json')}:
        (HERE/'community-exhausted.json').write_text(json.dumps(dict(at=time.time(),changed=len(candidates))))
        break
    if not any(active(n) for n in ('c2','c1','fixed-shared-objective')):
        h=boot_guard.host()
        newpanels=[p for p in (HERE/'spx-endpoints').glob('*/*/*.pt') if not (HERE/'spx-dev'/p.relative_to(HERE/'spx-endpoints')).with_suffix('.json').exists()]
        if boot_guard.allow(h) and next_worker(h['available'])=='c2':
            events=[json.loads(l) for l in (HERE.parent/'completion-20261203/resources/bounded-events.jsonl').read_text().splitlines()]
            prev=next((x for x in reversed(events) if x['name']=='c2' and x['at']>begin),{})
            if prev.get('event')=='exit' and prev['rc'] not in (0,75):break
            cmd=['taskset','-c','8,9','env','OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1','CUDA_VISIBLE_DEVICES=','PYANNOTE_METRICS_ENABLED=0','HF_HUB_OFFLINE=1','.artifacts/env/community/bin/python','-IB',str(HERE/'community.py'),'--remaining']
            subprocess.run(['python3','-IB','audit/run-20261205/start_worker.py','c2','4','7','6','36','36','3600','cpu',*cmd],env={**os.environ,'BASELINE_CUTOFF':end.isoformat()})
    time.sleep(15)
