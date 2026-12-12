"""Launch one preserved experiment inside a newly specified time window and original cgroup."""
import argparse
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import dispatch
parser=argparse.ArgumentParser()
parser.add_argument('job',choices=(*dispatch.spec,'c1','c2','panel'))
parser.add_argument('--minutes',type=int,required=True)
args=parser.parse_args()
if args.minutes<=0:parser.error('minutes must be positive')
root=here.parents[1]
name=args.job
env=dict(os.environ,BASELINE_SINGLE_WINDOW='1',BASELINE_CUTOFF=(datetime.now().astimezone()+timedelta(minutes=args.minutes)).isoformat())
if name in dispatch.spec:
    budget,hi,mx,stop,floor,cmd=dispatch.spec[name]
    start=42 if name=='spgate6' else 36
    if name=='dix6' and not dispatch.eligible_dix():sys.exit('Read-only NTFS is required')
    if name=='spgate6' and not (here/'spx-done.json').is_file():sys.exit('Matched endpoint receipt required')
    if name=='spgate6' and not dispatch.json.loads((here/'spx-done.json').read_bytes()).get('eligible_for_native'):sys.exit('Existing matched thresholds were not met')
    if name=='spx6':cmd=dispatch.SH('spx_next')
    kind='gpu'
else:
    start=46 if name=='c1' else 36
    kind='cpu'
    hi,mx,stop,floor= (15,18,16.5,36) if name=='c1' else (4,7,6,36)
    if name=='c1':
        cmd=['bash','-c','set -eu; .artifacts/env/community/bin/python -IB audit/final-20261206/c1_storage.py hydrate; exec bash audit/run-20261205/c1.sh']
    elif name=='panel':
        name='fixed-shared-objective'
        cmd=dispatch.SH('spx_eval')
    else:
        cmd=['taskset','-c','8,9','env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=1','HF_HUB_OFFLINE=1','PYANNOTE_METRICS_ENABLED=0','.artifacts/env/community/bin/python','-IB',str(here/'community.py'),'--remaining']
subprocess.run(['python3','-IB','audit/run-20261205/start_worker.py',name,*map(str,[hi,mx,stop,start,floor,args.minutes*60]),kind,*cmd],env=env,cwd=root,check=True)
