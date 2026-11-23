"""I/O boundary for the block-end, reference-blind SCOPE pilot."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT=Path(os.environ.get('SCOPE_RESULTS','results/scope'))
SCRATCH=Path(os.environ.get('SCOPE_SCRATCH','/dev/shm/multispeaker_scope_v1'))
MODEL=Path(os.environ['SCOPE_MODELS']) if 'SCOPE_MODELS' in os.environ else next(Path('..').glob('acoustic-spatial*/models'),Path('../acoustic-spatial/models')).resolve()
SR=16000
BLOCK=10
ORIGIN=40
WARM=2
COUNT=12
ARMS=('raw','channel','spatialnet')

def read(p):
    return json.loads(Path(p).read_text())

def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.partial')
    temp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1))
    temp.replace(p)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def register():
    if (ROOT/'protocol.json').exists():return
    population={}
    for line in open('results/manifests/sessions.jsonl'):
        s=json.loads(line)
        if s['dataset']!='notsofar' or s['split'] not in ('dev','test'):continue
        choices=sorted((r for r in s['recordings'] if r['channels']==7 and r['duration']>=ORIGIN+COUNT*BLOCK),key=lambda r:r['recording'])
        if choices:
            r=choices[0]
            population.setdefault(s['split'],[]).append(dict(session=s['session'],group=s['leakage_group'],recording=r['recording'],paths=r['audio_paths']))
    roster=[]
    for split,n in [('dev',7),('test',6)]:
        ranked=sorted(population[split],key=lambda s:hashlib.sha256(('scope-prefix-v1|'+s['session']).encode()).digest())
        for i,row in enumerate(ranked[:n]):
            roster.append(dict(**row,split='fit' if split=='dev' and i<4 else 'cal' if split=='dev' else 'test'))
    assert len({r['group'] for r in roster})==13
    save(ROOT/'protocol.json',dict(roster=roster,baseline='41b77abb9cb19f96ec5d93c1275f2a8577fd23e2',block=BLOCK,origin=ORIGIN,warmup=WARM,total_blocks=COUNT,
        enrollment='Community-1 unknown count on raw prefix of this excerpt up to each deadline. Historical output is immutable; overlapping prefix labels aligned to prior raw timeline.',
        selection='SHA256 ordered within official split. One lexicographically first synchronized 7-channel device; duration eligibility only. All 129 test meetings were previously exposed.',
        decisions='One last eligible >=0.5 s raw segment per block, else longest or gap; retrospective within closed block; no cross-block revision. Maintain immutable first-pass history in all arms.',
        actions='KEEP; RELABEL entire anchor; SPLIT latter portion at existing ASR boundary; MERGE into preceding nearby different speaker; SUSPECT_MISSING triggers re-check only.',
        active='channel contrast selector among six noncentral mics; or energy-selected output of frozen SpatialNet 10k. Rerun same diarizer and ASR. A single arm is chosen per block.',
        analysis='Dev fit four meetings, dev calibration three. Pick detection thresholds at <=10% calibration FPR; matched test FPR via randomized ROC interpolation for analysis only. 0.10 s net frame error defines an effective action. Bootstrap whole meetings. Offline oracle uses references only in scoring.',
        budgets='Measured processing wall seconds, each meeting. Chronological token bucket accrued at fixed multiples of block duration. Compare total and recheck-only cost, including first pass, inference and verification. Oracle pays first pass and action cost. No test budget or threshold optimization.'))
def waves(s):
    frames=[]
    for p in s['paths']:
        x,r=sf.read(p,start=ORIGIN*SR,frames=COUNT*BLOCK*SR,dtype='float32')
        assert x.ndim==1 and r==SR and len(x)==COUNT*BLOCK*SR
        frames.append(x)
    return np.stack(frames,axis=1)

def norm(x):
    x=np.asarray(x);return x/max(1.e-8,np.linalg.norm(x))

def key(s,i):return f"{s['session']}/{i:02d}"

def select_anchor(turns):
    if not turns:return None
    candidates=[j for j,t in enumerate(turns) if t['end']-t['start']>=.5]
    return max(candidates,key=lambda j:(turns[j]['end'],turns[j]['start'])) if candidates else max(range(len(turns)),key=lambda j:turns[j]['end']-turns[j]['start'])

if __name__=='__main__':register()
