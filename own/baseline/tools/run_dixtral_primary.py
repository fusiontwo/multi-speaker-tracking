"""Finish raw summary decoding from the verified CPU prefix and disjoint GPU shards."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
out = root / 'outputs'
python = root / 'env/dixtral-gpu/bin/python'
cutset = root / 'data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset_qa.jsonl.gz'
env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HUB_CACHE=str(root / 'hub'),
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')

with (root / 'dixtral-primary.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prefix = out / 'dixtral-summary'
    rows = (prefix / 'predictions.jsonl').read_bytes()
    receipt = json.loads((prefix / 'cpu-prefix.json').read_text())
    assert receipt['expected_start'] == 0 and len(rows.splitlines()) == receipt['count'] == 96
    assert hashlib.sha256(rows).hexdigest() == receipt['raw_sha256']
    shards = [prefix]
    for start in range(receipt['count'], 758, 32):
        shard = out / f'dixtral-summary-shard-{start:03d}'
        shards.append(shard)
        count = min(32, 758 - start)
        cmd = list(map(str, [python, 'recipes/dixtral_summary.py', cutset, shard, '--device', 'cuda',
                             '--encoder-batch', 1, '--start', start, '--count', count]))
        command_record = shard / 'command.json'
        if command_record.is_file():
            assert json.loads(command_record.read_text()) == cmd
            rows_file = shard / 'predictions.jsonl'
            if rows_file.is_file() and len(rows_file.read_text().splitlines()) == count:
                continue
            cmd.append('--resume')
        with (root / 'logs' / (shard.name + '.log')).open('a') as log:
            subprocess.run(['flock', root / 'large-gpu.lock', *cmd], cwd=base, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    dest = out / 'dixtral-summary-complete'
    if not (dest / 'shards.json').is_file():
        subprocess.run([python, 'recipes/dixtral_merge.py', cutset, dest, *shards], cwd=base, env=env, check=True)
    if not (dest / 'rouge.json').is_file():
        subprocess.run([python, 'recipes/dixtral_rouge.py', dest], cwd=base, env=env, check=True)
