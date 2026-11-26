"""Run a whole verified split with the official benchmark, and repeat it only after it matches."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from diarization_score_files import community_score_file

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
targets = dict(sdm=19.9, ihm=17.0, alimeeting=20.3, aishell4=11.7, msdwild=22.8,
               ava=44.6, ramc=20.8, voxconverse=11.2)
p = argparse.ArgumentParser()
p.add_argument('modes', nargs='+', choices=targets)
p.add_argument('--independent', action='store_true')
p.add_argument('--prefer-microphone1-wav', action='store_true',help='use verified seekable microphone-one PCM for a repeat when it fits in shared memory')
p.add_argument('--device', choices=('cuda','cpu'), default='cuda')
p.add_argument('--gpu-lock', type=Path, default=root/'large-gpu.lock')
args = p.parse_args()
for mode in args.modes:
    primary = root/'outputs'/('community-benchmark-'+mode)
    if args.independent:
        while not community_score_file(primary):
            time.sleep(30)
        score = json.loads(community_score_file(primary).read_text())['DER_percent']
        if abs(score-targets[mode]) > .1:
            continue
    env = 'community-independent' if args.independent else 'community'
    name = 'community-benchmark-' + ('independent-' if args.independent else '') + mode
    dest = root/'outputs'/name
    if community_score_file(dest):
        continue
    with (args.gpu_lock.open('a') if args.device=='cuda' else nullcontext()) as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        if community_score_file(dest):
            continue
        cmd = [root/'env'/env/'bin/python',base/'recipes/community_benchmark.py',mode,dest,'--device',args.device]
        if mode=='aishell4' and args.independent and args.prefer_microphone1_wav:
            proof = json.loads((base/'evidence/inputs/community-aishell-microphone1-encodings.json').read_text())
            assert all(proof['identical'][k] for k in ('DER_percent','csv_sha256','rttm_sha256','json_sha256'))
            rows = json.loads((base/'evidence/inputs/diarizen-test-splits.json').read_text())['AISHELL4']['recordings']
            assert len(rows)==20 and all(r['sample_rate']==16000 for r in rows)
            bytes_needed = sum(2*r['frames']+4096 for r in rows)
            if shutil.disk_usage('/dev/shm').free >= bytes_needed:
                cmd.append('--microphone1-wav')
        with (root/'logs'/(name+'.log')).open('a') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,
                           env=dict(os.environ,HF_HUB_OFFLINE='1',PYANNOTE_METRICS_ENABLED='0',
                                    OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1'))
        assert community_score_file(dest)
