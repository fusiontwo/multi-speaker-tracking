"""Run four predeclared revision comparisons plus one known-count intervention."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=(ROOT/'.artifacts').resolve()
OUTPUT=ART/'outputs/community-published-msdwild-20261203'/'vbx'
OUTPUT.mkdir(exist_ok=True)
PYTHON=str(ART/'env/community/bin/python')
READ=lambda p: json.loads(p.read_bytes())

def run(uid, side, force=0):
    tree=ART/'src'/('community' if side=='release' else 'community-benchmark-20250814')
    audio=ART/'data/msdwild/raw_wav'/(uid+'.wav')
    env=dict(os.environ, PYTHONPATH=str(tree/'src'),CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',PYANNOTE_METRICS_ENABLED='0')
    runs=OUTPUT/(uid+'-'+side+'-'+str(force))
    runs.mkdir(exist_ok=True)
    for old in sorted(runs.glob('*/vbx.json')):
        assert READ(old)['driver']==hashlib.sha256((HERE/'cluster_stage.py').read_bytes()).hexdigest()
        return old.parent
    folder=runs/str(time.time_ns())
    subprocess.run([PYTHON,'-B',str(HERE/'cluster_stage.py'),str(audio),str(folder),str(tree),str(force)],env=env,check=True)
    return folder

rows=READ(ROOT/'evidence/inputs/community-msdwild-rttm-labels.json')['rows']
stats={}
panel={}
for collision in (False,True):
    ids=[uid for uid,row in rows.items() if row['label_collision']==collision and uid!='01226']
    ids.sort(key=lambda uid:((ART/'data/msdwild/raw_wav'/(uid+'.wav')).stat().st_size,uid))
    for uid in ids[:2]:
        current,previous=(run(uid,side) for side in ('release','august'))
        path=OUTPUT/(uid+'.json')
        subprocess.run([PYTHON,'-IB',str(ROOT/'tools/compare_community_dependencies.py'),'--current',str(current),
                        '--historical',str(previous),'--source-control','--dataset','msdwild','--report',str(path)],check=True)
        score=READ(path)
        assert score['audio_sha256']==rows[uid]['input_sha256']
        c,p=[READ(f/'vbx.json')['observation'] for f in (current,previous)]
        panel[uid]=dict(collision=collision,release=c,august=p,stages={r['stage']:r['byte_identical'] for r in score['stages']},
                        matched_full=score['full_split_recording_rttm']['matches_each_probe'],rttm_equal=score['rttm_byte_identical'],trace=str(path))
        if not stats:
            ctrl=run(uid,'release',c['centroids']+1)
            x=READ(ctrl/'vbx.json')
            stats=dict(id=uid,path=str(ctrl),result=x,branch_observed=x['observation']['kmeans_calls']>0)
output=HERE/'cluster-panel.json'
tmp=output.with_suffix('.pending')
tmp.write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),registration=hashlib.sha256((HERE/'cluster-registration.md').read_bytes()).hexdigest(),panel=panel,positive_control=stats),indent=1)+'\n')
tmp.replace(output)
