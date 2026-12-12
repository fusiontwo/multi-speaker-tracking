"""Score the complete official split as soon as the current diarization meeting commits."""
import datetime,json,subprocess,time
from pathlib import Path
run=Path(__file__).resolve().parents[1];dst=next((run.parents[1]/'experiments').glob('E12*/results/'+run.name))
end=datetime.datetime.fromisoformat(json.loads((run/'configs/plan.json').read_text())['deadline']).timestamp()
receipt=run/'checkpoints/deploy_remaining_audio.json'
if receipt.exists():raise SystemExit(0)
while time.time()<end:
    n=len(list((dst/'diarizen').glob('*.json')))
    if n>=42:
        rc=subprocess.run(['systemctl','--user','restart','proposal-overnight-20261203-safe.service']).returncode
        p=receipt.with_suffix('.partial')
        p.write_text(json.dumps(dict(committed=n,code=rc,time=datetime.datetime.now().astimezone().isoformat()))+'\n');p.replace(receipt)
        break
    time.sleep(2)
