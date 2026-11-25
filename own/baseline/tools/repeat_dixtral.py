"""Re-decode all 758 summaries in a dedicated installation when the full primary result matches."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
out=root/'outputs'
decoder=root/'env/dixtral-independent/bin/python'
cutset=root/'data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset_qa.jsonl.gz'
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',HF_HUB_CACHE=str(root/'hub'))
lock=(root/'dixtral-repeat.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
primary=out/'dixtral-summary-complete/rouge.json'
while not primary.is_file():time.sleep(45)
score=json.loads(primary.read_text())
assert score['recordings']==160 and score['prompts']==758
if abs(score['rougeL_percent']-41.4)>.1:raise SystemExit(0)
dest=out/'dixtral-independent-complete'
if (dest/'rouge.json').is_file():raise SystemExit(0)
shards=[]
with (root/'logs/dixtral-independent-summary.log').open('a') as log:
    def run(cmd):subprocess.run(list(map(str,cmd)),env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for start in range(0,758,32):
        shard=out/f'dixtral-independent-shard-{start:03d}'
        shards.append(shard)
        n=min(32,758-start)
        rows=shard/'predictions.jsonl'
        if rows.exists() and len(rows.read_text().splitlines())==n:continue
        run(['flock',root/'large-gpu.lock',decoder,base/'recipes/dixtral_summary.py',cutset,shard,'--device','cuda',
             '--encoder-batch',1,'--start',start,'--count',n]+(['--resume'] if (shard/'command.json').is_file() else []))
    if not (dest/'shards.json').is_file():run([decoder,base/'recipes/dixtral_merge.py',cutset,dest,*shards])
    run([decoder,base/'recipes/dixtral_rouge.py',dest])
