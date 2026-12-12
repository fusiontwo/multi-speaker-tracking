"""Locate changed activity decisions between the two source-documented AMI speaker bounds."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

base = Path(__file__).resolve().parents[1]
outputs = (base/'.artifacts/outputs').resolve()
report = {}
for split, released in [('dev','ls-ami-dev'), ('test','ls-ami-main')]:
    wider = outputs/f'lseend-ami-{split}-training-max'
    manifest = json.loads((wider/'score.json').read_text())
    rows = []
    for row in manifest['inputs']:
        previous = outputs/released/(row['uid']+'.h5')
        current = wider/previous.name
        assert hashlib.sha256(current.read_bytes()).hexdigest()==row['posterior_sha256']
        with h5py.File(previous) as f, h5py.File(current) as g:
            primary = np.asarray(f['T_hat']) > .5
            candidate = np.asarray(g['T_hat']) > .5
        assert primary.shape==(row['frames'],4) and candidate.shape==(row['frames'],5)
        fifth = candidate[:,-1]
        assert int(fifth.sum())==row['fifth_head_active_frames']
        changes = primary != candidate[:,:4]
        affected = np.any(changes,axis=1)
        rows.append(dict(uid=row['uid'], frames=row['frames'],
            four_head_posterior_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
            five_head_posterior_sha256=row['posterior_sha256'],
            changed_shared_decisions=int(changes.sum()), frames_with_shared_changes=int(affected.sum()),
            shared_change_with_inactive_fifth=int((affected & ~fifth).sum()),
            changed_decisions_per_head=changes.sum(axis=0).tolist(), fifth_active=int(fifth.sum())))
    keys=('frames','fifth_active','changed_shared_decisions','frames_with_shared_changes','shared_change_with_inactive_fifth')
    report[split]=dict(recordings=rows, totals={key:sum(r[key] for r in rows) for key in keys})
dest=base/'evidence/inputs/lseend-shared-heads.json'
dest.write_text(json.dumps(report,indent=2)+'\n')
print({split:part['totals'] for split,part in report.items()})
