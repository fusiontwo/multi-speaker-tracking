"""Finish disjoint Dixtral raw-audio summary shards and score the complete split."""
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
out = root / 'outputs'
python = root / 'env/dixtral-gpu/bin/python'
cutset = root / 'data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset_qa.jsonl.gz'
env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HUB_CACHE=str(root / 'hub'),
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')

parser=argparse.ArgumentParser()
parser.add_argument('--tail-from',type=int,help='also process a disjoint tail while the main queue handles earlier prompts')
parser.add_argument('--shards-per-lease',type=int,default=1)
parser.add_argument('--gpu-lock',type=Path,default=root/'large-gpu.lock')
parser.add_argument('--while-process',type=int,help='Yield between shards when the colocated GPU window closes.')
parser.add_argument('--finish-only',action='store_true',help='Wait for every existing shard and publish the complete score without a GPU.')
args=parser.parse_args()
starts=list(range(96,758,32))
if args.tail_from is not None and args.tail_from not in starts:
    parser.error('--tail-from must be a shard start (96, 128, …, 736)')
if args.shards_per_lease<1:
    parser.error('--shards-per-lease must be positive')
if args.finish_only and args.tail_from is not None:
    parser.error('--finish-only verifies every shard')


def pending_command(start):
    shard=out/f'dixtral-summary-shard-{start:03d}'
    count=min(32,758-start)
    cmd=list(map(str,[python,'recipes/dixtral_summary.py',cutset,shard,'--device','cuda',
                      '--encoder-batch',1,'--start',start,'--count',count]))
    path=shard/'command.json'
    if path.is_file():
        assert json.loads(path.read_text())==cmd
        rows=shard/'predictions.jsonl'
        if rows.is_file() and len(rows.read_text().splitlines())==count:
            return None
        cmd.append('--resume')
    return cmd


with (root/'dixtral-primary.lock').open('a') if args.tail_from is None and not args.finish_only else nullcontext() as guard:
    if guard is not None:
        fcntl.flock(guard,fcntl.LOCK_EX | fcntl.LOCK_NB)
    prefix=out/'dixtral-summary'
    rows=(prefix/'predictions.jsonl').read_bytes()
    receipt=json.loads((prefix/'cpu-prefix.json').read_text())
    assert receipt['expected_start']==0 and len(rows.splitlines())==receipt['count']==96
    assert hashlib.sha256(rows).hexdigest()==receipt['raw_sha256']
    if args.finish_only:
        while any(pending_command(start) for start in starts):
            time.sleep(20)
    planned=[start for start in starts if (args.tail_from is None or start>=args.tail_from) and pending_command(start)]
    for index in range(0,len(planned),args.shards_per_lease):
        with args.gpu_lock.open('a') as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            for start in planned[index:index+args.shards_per_lease]:
                if args.while_process and not Path(f'/proc/{args.while_process}').exists():
                    print('GPU window ended. Completed raw shards are preserved.',flush=True)
                    raise SystemExit(0)
                cmd=pending_command(start)
                if cmd:
                    with (root/'logs'/f'dixtral-summary-shard-{start:03d}.log').open('a') as log:
                        subprocess.run(cmd,cwd=base,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    if args.tail_from is None:
        dest=out/'dixtral-summary-complete'
        shards=[prefix,*[out/f'dixtral-summary-shard-{s:03d}' for s in starts]]
        if not (dest/'shards.json').is_file():
            subprocess.run([python,'recipes/dixtral_merge.py',cutset,dest,*shards],cwd=base,env=env,check=True)
        if not (dest/'rouge.json').is_file():
            subprocess.run([python,'recipes/dixtral_rouge.py',dest],cwd=base,env=env,check=True)
