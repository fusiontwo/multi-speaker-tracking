"""Summarize full unfiltered RSL outputs without assuming a VAD or angle calibration."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument('run',type=Path)
args=parser.parse_args()
rows=json.loads((args.run/'recordings.json').read_text())
assert len(rows)==len({r['file'] for r in rows})==80
reported=[]
bins=np.linspace(0,360,37,endpoint=False)
hist=Counter()
for row in rows:
    match=re.fullmatch(r'test_(\d+)_(\d+)_t(\d+)\.wav',row['file'])
    assert match
    dist,azimuth,take=map(int,match.groups())
    f=args.run/row['output']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256']
    prob=np.load(f)['azimuth']
    assert prob.shape==(row['frames'],38)
    winners=prob.argmax(1)
    hist.update(map(int,winners))
    found=winners!=37
    delta=np.abs((bins[winners[found]]-azimuth+180)%360-180)
    reported.append(dict(file=row['file'],distance_cm=dist,label_degrees=azimuth,take=take,frames=len(prob),
                         detected_frames=int(found.sum()),no_source_frames=int((~found).sum()),
                         nominal_label_detected_MAE_deg=float(delta.mean()) if len(delta) else None))
geometry_path = args.run / 'array-geometry.json'
geometry = json.loads(geometry_path.read_text())['frame'] if geometry_path.exists() else 'ODAS board axes'
report=dict(recordings=len(rows),frames=sum(hist.values()),class_histogram=dict(sorted(hist.items())),
            detected_frames=sum(v for k,v in hist.items() if k!=37),no_source_frames=hist[37],
            input_geometry=geometry, condition='All frame centers and filename azimuth. Exact author VAD unverified.',items=reported)
(args.run/'all-frames-diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='items'})
