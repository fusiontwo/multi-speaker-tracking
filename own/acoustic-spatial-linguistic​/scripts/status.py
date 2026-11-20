import json
from pathlib import Path
import datetime
import argparse

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--run');args=parser.parse_args()
extension=ROOT/'results/extension_20261116'
run=Path(args.run).resolve() if args.run else extension if (extension/'state.json').exists() else (ROOT/'results/latest').resolve() if (ROOT/'results/latest').exists() else ROOT/'results/overnight_20261116'
candidate=ROOT/'configs'/(run.name.split('_')[0]+'_queue.json')
queue_file=candidate if candidate.exists() else ROOT/'configs/queue.json'
queue=json.loads(queue_file.read_text())
print('Run:',run)
state=json.loads((run/'state.json').read_text()) if (run/'state.json').exists() else {}
for job in queue['jobs']:
    row=state.get(job['id'],{})
    print(f'{job["id"]:32} {row.get("status","pending"):10} {row.get("reason","")}')
if (run/'heartbeat.json').exists():
    beat=json.loads((run/'heartbeat.json').read_text())
    print('Heartbeat:',datetime.datetime.fromtimestamp(beat['time']).isoformat(),beat['job'],'PID',beat['pid'])
print('Guide-wide completion is separate; see report/requirements.json or report/coverage.json for requirements lacking evidence.')
