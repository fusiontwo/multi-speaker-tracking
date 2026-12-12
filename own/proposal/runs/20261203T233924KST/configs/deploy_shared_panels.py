"""Adopt the shared 30B server after the first uninterrupted archive-order tranche."""
import datetime,json,sqlite3,subprocess,time
from pathlib import Path
run=Path(__file__).resolve().parents[1]
dst=next((run.parents[1]/'experiments').glob('E03*/results/'+run.name+'/original_replay.sqlite'))
receipt=run/'checkpoints/shared_panel_schedule.json'
end=datetime.datetime.fromisoformat(json.loads((run/'configs/plan.json').read_text())['deadline']).timestamp()
if receipt.exists():raise SystemExit(0)
while time.time()<end:
    with sqlite3.connect('file:'+str(dst)+'?mode=ro',uri=True) as db:n=db.execute('select count(*) from records').fetchone()[0]
    if n>=256:
        proc=subprocess.run(['systemctl','--user','restart','proposal-overnight-20261203-safe.service'])
        tmp=receipt.with_suffix('.partial')
        tmp.write_text(json.dumps(dict(committed=n,restart_rc=proc.returncode,time=datetime.datetime.now().astimezone().isoformat()),indent=2)+'\n');tmp.replace(receipt)
        break
    time.sleep(5)
