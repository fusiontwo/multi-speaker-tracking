"""Paths and fixed evaluation cohort. Run modules from own/baseline."""
import hashlib
import json
import os
from pathlib import Path

OUT = Path(os.environ.get('DIRECTION_RESULTS','results/research_direction'))
OLD = Path('results/baseline_reanalysis')
MANIFEST = Path('results/manifests_20261122/sessions.jsonl')
MC = Path('results/metrics/baseline_qualification/mca_spatial_repair')
MODEL = Path('checkpoints/espnet_libricss_xvector/0012_diarization_v1/exp/xvector_nnet_1a')
AUDIT = Path('results/metrics/final_implementation_audit/checkpoints.json')


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sessions():
    return {s['session']: s for s in map(json.loads, MANIFEST.open()) if s['dataset'] == 'notsofar'}


def select():
    manifest = sessions()
    test = [(p.stem, read(p)['native_recording'], p) for p in sorted((OLD/'native_activity').glob('*.json'))]
    dev = sorted(s for s, row in manifest.items() if row['split'] == 'dev'
                 and any(r['recording'] == 'mc_plaza_0' for r in row['recordings']))[:4]
    assert len(test) == 18 and all(manifest[s]['split'] == 'test' for s, _, _ in test)
    return [(s, 'mc_plaza_0', OUT/'activity'/(s+'.json')) for s in dev] + test


def recording(row, name):
    return next(r for r in row['recordings'] if r['recording'] == name)

def create_cohort():
    manifest = sessions()
    rows=[]
    for sid,name,activity in select():
        s=manifest[sid]
        r=recording(s,name)
        rows.append(dict(session=sid,split=s['split'],recording=name,activity=str(activity),
                         audio_paths=r['audio_paths'],channels=r['channels'],duration=r['duration']))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'activity').mkdir(exist_ok=True)
    save(OUT/'audio_cohort.json',rows)


def plan():
    return [(s['session'],s['recording'],Path(s['activity'])) for s in read(OUT/'audio_cohort.json')]


if __name__=='__main__':
    create_cohort()
