"""Continue the released Table 4 questions from original audio under bounded GPU leases."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
out=root/'outputs'
folder=out/'dixtral-table4-qa'
cutset=root/'data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset_qa.jsonl.gz'
roster=json.loads((base/'evidence/inputs/dixtral-eval-roster.json').read_text())
counts=roster['public_annotation_counts']
total=2*sum(counts[k] for k in ('entity','topic','yes_no','detail','emotion','gender'))
env=dict(os.environ,HF_HUB_OFFLINE='1',HF_HUB_CACHE=str(root/'hub'),OMP_NUM_THREADS='1',
         OPENBLAS_NUM_THREADS='1',DIXTRAL_QA_LEASE_SIZE='64')
guard=(root/'dixtral-table4-qa.lock').open('a')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
while not (out/'dixtral-summary-complete/rouge.json').is_file():
    time.sleep(30)

def count():
    path=folder/'predictions.jsonl'
    return len(path.read_bytes().splitlines()) if path.is_file() else 0

completed=count()
while completed<total:
    with (root/'large-gpu.lock').open('a') as gpu:
        fcntl.flock(gpu,fcntl.LOCK_EX)
        cmd=[root/'env/dixtral-gpu/bin/python','recipes/dixtral_summary.py',cutset,folder,'--device','cuda',
             '--encoder-batch','1','--qa']
        if (folder/'command.json').is_file():
            cmd.append('--resume')
        subprocess.run(cmd,cwd=base,env=env,check=True)
    current=count()
    assert completed<current<=total
    completed=current
    print(f'{completed}/{total} published Table 4 audio questions decoded',flush=True)
subprocess.run([sys.executable,'tools/verify_dixtral_questions.py'],cwd=base,check=True)
