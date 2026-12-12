from datetime import datetime
import json
from pathlib import Path
import subprocess
import time
import os
import sys
here=Path(__file__).resolve().parent
end=datetime.fromisoformat('2026-12-07T04:05:11+09:00')
sys.path.insert(0,str(here.parent/'completion-20261203/dicow/recovery'))
import boot_guard
sys.path.insert(0,str(here))
from cpu_turn import next_worker
since=datetime.fromisoformat('2026-12-06T16:15:11+09:00').timestamp()
name='fixed-shared-objective'
while time.time()<end.timestamp()-30:
    cps=sorted((here/'spx-endpoints').glob('*/*/*.pt'))
    pending=[p for p in cps if not (here/'spx-dev'/p.relative_to(here/'spx-endpoints')).with_suffix('.json').exists()]
    if pending and subprocess.run(['systemctl','--user','is-active','--quiet','baseline-dec05-'+name]).returncode:
        events=here.parent/'completion-20261203/resources/bounded-events.jsonl'
        last=next((r for l in reversed(events.read_text().splitlines()) if (r:=json.loads(l))['name']==name and r['at']>=since),None)
        load_state=subprocess.run(['systemctl','--user','show','baseline-dec05-'+name,'-p','LoadState','--value'],capture_output=True,text=True).stdout.strip()
        if load_state not in ('not-found',''):
            time.sleep(10)
            continue
        host=boot_guard.host()
        reserve=last.get('memory',0) if last and last['event']=='guard-stop' else 0
        occupied=any(subprocess.run(['systemctl','--user','is-active','--quiet','baseline-dec05-'+other]).returncode==0 for other in ('c1','c2'))
        if occupied or not boot_guard.allow(host) or host['available']-reserve<36*2**30 or next_worker(host['available'])!=name:
            time.sleep(20)
            continue
        if last and last['event']=='exit' and last['rc'] not in (0,75):break
        subprocess.run(['python3','-IB','audit/run-20261205/start_worker.py',name,'4','7','6','36','36','5000','cpu','bash',str(here/'spx_eval.sh')],env={**os.environ,'BASELINE_CUTOFF':end.isoformat()})
    time.sleep(10)
