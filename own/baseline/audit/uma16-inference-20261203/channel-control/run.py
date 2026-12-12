import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

D = Path(__file__).resolve().parent
run = json.loads((D.parent/'metrics.json').read_bytes())
for name in ('community','diarizen-v2','lseend','nemotron'):
    row = run['results'][name]
    args = list(row['command'])
    assert hashlib.sha256(Path(args[5]).read_bytes()).hexdigest() == row['input_sha256']
    args[6] = str(D / (name + '.rttm'))
    args[args.index('--uma16-channels')+1] = '15'
    receipt = D / (name+'.resources')
    output = Path(args[6])
    if receipt.exists() and output.exists() and receipt.read_text().strip().endswith('exit=0'):
        continue
    with (D/(name+'.log')).open('w') as log:
        subprocess.run(['/usr/bin/time','-o',str(receipt),'-f','wall=%e rss_kib=%M exit=%x',*args],
                       cwd=D.parents[2], stdout=log, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                                MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
