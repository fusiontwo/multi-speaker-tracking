"""Project serial ArrayDPS inference time from verified, completed primary trials and the full frame rosters."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys


base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base/'recipes'))
from arraydps_spatial_benchmark import ROOT, TABLES, restored_roster, verified

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=base/'evidence/inputs/arraydps-measured-time.json')
args=parser.parse_args()

rosters = {k: restored_roster(k) for k in {m[0] for m in TABLES.values()}}
rows = []
for table, (speakers, channels) in TABLES.items():
    roster = rosters[speakers]
    root = ROOT/'outputs'/f'arraydps-table{table}-primary'
    records = []
    for file in sorted(root.glob('[0-9][0-9][0-9][0-9]/trial[0-4]/recordings.json')):
        index = int(file.parent.parent.name)
        trial = int(file.parent.name[-1])
        seed = speakers*100_000_000 + channels*100_000 + index*5 + trial
        verified(file.parent, roster[index], channels, seed)
        data = json.loads(file.read_bytes())
        assert data['device']=='cuda' and data['inference_seconds'] > 0
        records.append(dict(index=index,trial=trial,frames=data['frames'],seconds=data['inference_seconds'],
                            sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    first = [r for r in records if r['index']==0]
    later = [r for r in records if r['index']>0]
    assert len(first)==5 and later
    total_frames = sum(r['files']['mix']['frames'] for r in roster)*5
    trials = len(roster)*5
    rows.append(dict(table=table,planned_trials=trials,complete=len(records),completed_receipts=records,
                     measured_utterances=len({r['index'] for r in records}),planned_audio_frames=total_frames,
                     first_utterance_rate_days=trials*mean(r['seconds'] for r in first)/86400,
                     later_utterances_rate_days=trials*mean(r['seconds'] for r in later)/86400,
                     later_time_per_frame_days=total_frames*sum(r['seconds'] for r in later)/
                                               sum(r['frames'] for r in later)/86400))
scenarios = {k:sum(r[k] for r in rows) for k in
             ('first_utterance_rate_days','later_utterances_rate_days','later_time_per_frame_days')}
report = dict(utc=datetime.now(timezone.utc).isoformat(),serial_first_pass_inference_days=scenarios,
              completed_trials=sum(r['complete'] for r in rows),planned_trials=sum(r['planned_trials'] for r in rows),
              tables=rows,limits=['Chronological early recordings, without random sampling of recording lengths or system load.',
                                  'Daily estimates exclude model startup, scoring, time waiting for the GPU and storage, and independent repeats.',
                                  'The estimate per audio frame assumes proportional scaling through zero.'])
args.output.write_text(json.dumps(report,indent=2)+'\n')
print(report['completed_trials'],scenarios)
