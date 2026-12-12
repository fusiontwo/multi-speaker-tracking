"""Switch the bounded worker schedule at the end of the existing high-dose batch."""
import datetime
import json
import subprocess
import time
from pathlib import Path
run=Path(__file__).resolve().parents[1]
receipt=run/'checkpoints/late_schedule_deployment.json'
cutoff=datetime.datetime.fromisoformat(json.loads((run/'configs/plan.json').read_text())['deadline']).timestamp()
if receipt.exists():raise SystemExit(0)
while time.time()<cutoff:
    log=run/'logs/recovery_queue.jsonl'
    entries=[json.loads(s) for s in log.read_text().splitlines() if s.endswith('}')]
    complete=[e for e in entries if e.get('job')=='external_paired_dose' and e.get('state')=='finished']
    if complete:
        code=subprocess.run(['systemctl','--user','restart','proposal-overnight-20261203-safe.service']).returncode
        temp=receipt.with_suffix('.partial')
        temp.write_text(json.dumps(dict(after=complete[-1],restart_rc=code,time=datetime.datetime.now().astimezone().isoformat()),indent=2)+'\n')
        temp.replace(receipt)
        raise SystemExit(code)
    time.sleep(1)
