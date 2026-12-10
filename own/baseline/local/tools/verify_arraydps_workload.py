"""Calculate exact output payloads from both complete test rosters and report measured first-recording runtimes."""
import hashlib
import json
from pathlib import Path
from statistics import mean


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
tables = []
for table, speakers, channels in [(2,2,4),(4,2,2),(5,2,3),(7,3,4)]:
    roster = json.loads((root/f'data/arraydps/merl-{speakers}mix-test/manifest.json').read_text())
    verified = json.loads((base/f'evidence/inputs/arraydps-{speakers}mix-unprocessed.json').read_text())
    assert len(roster)==verified['mixtures']==3000
    frames = sum(r['files']['mix']['frames'] for r in roster)
    assert frames == verified['sample_frames']
    prefix = root/f'outputs/arraydps-table{table}-primary/0000'
    measured = []
    for i in range(5):
        path = prefix/f'trial{i}/recordings.json'
        row = json.loads(path.read_text())
        assert row['mixture_sha256']==roster[0]['files']['mix']['sha256'] and row['channels']==list(range(1,channels+1))
        assert row['steps']==400 and row['frames']==roster[0]['files']['mix']['frames']
        measured.append(dict(seconds=row['inference_seconds'],frames=row['frames'],
                             compressed_bytes=(path.parent/'reference_channel.npz').stat().st_size,
                             inference_receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    trials = len(roster)*5
    projection = mean(r['seconds'] for r in measured)*trials/86400
    tables.append(dict(table=table, speakers=speakers, microphones=channels, observations=len(roster), trials=trials,
                       frames=frames, raw_estimated_sample_bytes=frames*speakers*5*4,
                       first_recording_trials=measured,first_recording_rate_days=projection))
report = dict(tables=tables, first_pass_trials=sum(r['trials'] for r in tables),steps_per_trial=400,
              first_pass_float32_bytes=sum(r['raw_estimated_sample_bytes'] for r in tables),
              first_recording_rate_days=sum(r['first_recording_rate_days'] for r in tables),
              interpretation='Serial time if every trial ran at the mean of the five observed first-recording trials in its table. Recording lengths and concurrent GPU load vary. Excludes queueing, scoring, and independent repeats.')
assert report['first_pass_trials']==60000 and report['first_pass_float32_bytes']==24197047140
(base/'evidence/inputs/arraydps-run-cost.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['first_pass_trials'],report['first_pass_float32_bytes'],report['first_recording_rate_days'])
