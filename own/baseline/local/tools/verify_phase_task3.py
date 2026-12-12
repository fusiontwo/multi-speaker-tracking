"""Check every Task 3 input receipt and recompute recording, split and frame aggregates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import os


base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
parser=argparse.ArgumentParser()
parser.add_argument('--independent',action='store_true')
args=parser.parse_args()
primary=root/'outputs/phase-locata-moving'
run=primary.with_name(primary.name+'-independent') if args.independent else primary
report = json.loads((run/'all-frames-diagnostic.json').read_text())
config = json.loads((run/'configuration.json').read_text())
assert not report['pilot'] and config['channels']==list(range(8)) and config['window_s']==.25
pose = {r['file']:r for r in json.loads((root/'data/phase-locata-task3/manifest.json').read_text())}
roster = {tuple(Path(f).parts[:3]) for f in pose}
assert len(roster)==8 and len(pose)==16 and len(report['per_recording'])==8
assets = []
comparisons = []
if args.independent:
    import numpy as np
    assert config['independent'] and config['python']==str(root/'env/phasecoder-independent/bin/python')
    assert config['scorer_python']==str(root/'env/community-independent/bin/python')
    assert (primary/'layout.json').read_bytes()==(run/'layout.json').read_bytes()
for row in report['per_recording']:
    split, task, recording = Path(row['source']).parts[:3]
    roster.remove((split,task,recording))
    folder = run/(split+'-'+recording)
    rec, = json.loads((folder/'recordings.json').read_text())
    assert rec['input_sha256']==row['input_sha256'] and rec['frames']==row['frames']
    posterior = folder/rec['output']
    assert hashlib.sha256(posterior.read_bytes()).hexdigest()==row['posterior_sha256']==rec['sha256']
    if args.independent:
        original=primary/folder.name
        first,=json.loads((original/'recordings.json').read_text())
        assert rec['previous_raw_run'] is None
        assert {r['file']:r for r in first['assets']}=={r['file']:r for r in rec['assets']}
        earlier=original/first['output']
        assert not os.path.samefile(earlier,posterior) and hashlib.sha256(earlier.read_bytes()).hexdigest()==first['sha256']
        with np.load(earlier,allow_pickle=False) as a,np.load(posterior,allow_pickle=False) as b:
            left,right=a['azimuth'],b['azimuth']
        assert left.shape==right.shape==(rec['frames'],38)
        comparisons.append(dict(source=row['source'],primary_sha256=first['sha256'],independent_sha256=rec['sha256'],
                                max_abs=float(np.abs(left-right).max()),changed_probabilities=int(np.count_nonzero(left!=right))))
    assert row['detected']+row['no_source']==row['evaluated_centers']<=row['frames']
    assert len(rec['assets'])==6
    for item in rec['assets']:
        assert Path(item['file']).parts[:3]==(split,task,recording)
        assert item['url']==f'https://zenodo.org/records/3630471/files/{split}.zip' and len(item['crc32'])==8
        if item['file'] in pose:
            assert item==pose[item['file']]
        if item['file']==row['source']:
            assert item['sha256']==row['input_sha256']
    assets.extend(rec['assets'])
assert not roster and len({r['file'] for r in assets})==48
for split, summary in [('pooled',report['pooled']), *report['splits'].items()]:
    rows=[r for r in report['per_recording'] if split=='pooled' or r['source'].startswith(split+'/')]
    for count,field in [('frames','frames'),('speech_centers','evaluated_centers'),('detected','detected')]:
        assert summary[count]==sum(r[field] for r in rows)
    for metric,total,count in [('external_vad_MAE_deg','external_vad_error_sum','speech_centers'),
                               ('detected_MAE_deg','sum_angular_error','detected')]:
        assert math.isclose(summary[metric],math.fsum(r[total] for r in rows)/summary[count],abs_tol=1e-10)
for k,v in report['equal_split_average'].items():
    assert math.isclose(v,.5*(report['splits']['dev'][k]+report['splits']['eval'][k]),abs_tol=1e-10)
report.update(configuration=config,source_assets=assets)
if args.independent:
    report['comparisons']=comparisons
name = 'phase-locata-task3-independent.json' if args.independent else 'phase-locata-task3-full.json'
(base/'evidence/inputs'/name).write_text(json.dumps(report,indent=2)+'\n')
print(report['pooled'],report['equal_split_average'])
