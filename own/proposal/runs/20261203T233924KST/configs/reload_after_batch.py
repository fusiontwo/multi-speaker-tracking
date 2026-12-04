"""Deploy the updated run manifest only after the currently committed 30B batch finishes."""
import datetime,json,subprocess,time
from pathlib import Path
log=Path(__file__).resolve().parents[1]/'logs/recovery_queue.jsonl'
start=next(r['time'] for r in reversed(list(map(json.loads,log.read_text().splitlines()))) if r.get('job')=='30b' and r['state']=='started')
while datetime.datetime.now().astimezone().hour<9:
    rows=list(map(json.loads,log.read_text().splitlines()))
    if any(r.get('job')=='30b' and r['state']=='finished' and r['time']>=start for r in rows):
        subprocess.run(['systemctl','--user','restart','proposal-overnight-20261203-safe'],check=True);break
    time.sleep(2)
