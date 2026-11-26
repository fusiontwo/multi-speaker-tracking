"""Run raw paper-decoder evaluations with oracle turns or the aligned meeting predictions."""
import argparse
import json
import os
import subprocess
import time

from dicow_runs import base, conditions, reference_path, restore_noise_inputs, root, verify_run

parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=('oracle', 'aligned-meetings', 'aligned'))
parser.add_argument('--datasets',nargs='+',choices=[c[1] for c in conditions],
                    help='Run only these official splits, in the configured evaluation order.')
parser.add_argument('--wait-inputs',action='store_true',help='Wait for a cutset or WHAM! audio being restored by another process.')
args = parser.parse_args()
mask = args.mode != 'oracle'
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1')
decoder = root / 'env/dicow-paper/bin/python'
for _, suffix, n, _, _, stem in conditions:
    if args.datasets and suffix not in args.datasets:
        continue
    if args.mode == 'aligned-meetings' and suffix not in ('ami-ihm', 'nsf'):
        continue
    ref = reference_path(stem)
    dest = root / 'outputs' / f"dicow-{suffix}-{'diar' if mask else 'oracle'}-ctc"
    if verify_run(dest, ref, n, 'dicow-paper', mask) is not None:
        continue
    cmd = [decoder, base / 'recipes/dicow_batches.py', ref, dest, '--expected', str(n),
           '--group-size', '1' if n <= 160 else '32']
    if args.wait_inputs and suffix.endswith('-both'):
        noise = root/'data/wham-test'
        while not (noise/'manifest.json').is_file():
            time.sleep(45)
        records = json.loads((noise/'manifest.json').read_text())['files']
        while not all((noise/r['file']).is_file() for r in records):
            time.sleep(45)
    restore_noise_inputs(suffix, ref, decoder)
    if mask:
        if suffix == 'ami-sdm':
            filename = 'ami/ami-sdm_cutset_test.jsonl.gz'
        elif suffix in ('ami-ihm', 'nsf'):
            filename = f'dicow-{suffix}.jsonl.gz'
        else:
            filename = f'{suffix}.jsonl.gz'
        aligned = root/'data/manifests-diar'/filename
        while args.wait_inputs and not aligned.is_file():
            time.sleep(45)
        if not aligned.is_file():
            raise FileNotFoundError(f'Create the full aligned cutset for {suffix} at {aligned}')
        cmd.extend(['--diarization', aligned])
    with (root / 'logs' / (dest.name + '.log')).open('a') as log:
        subprocess.run(cmd, cwd=base, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    verify_run(dest, ref, n, 'dicow-paper', mask)
