"""Run raw paper-decoder evaluations with oracle turns or the aligned meeting predictions."""
import argparse
import os
import subprocess

from dicow_runs import base, conditions, reference_path, root, verify_run

parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=('oracle', 'aligned-meetings', 'aligned'))
parser.add_argument('--datasets',nargs='+',choices=[c[1] for c in conditions],
                    help='Run only these official splits, in the configured evaluation order.')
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
    if mask:
        if suffix == 'ami-sdm':
            filename = 'ami/ami-sdm_cutset_test.jsonl.gz'
        elif suffix in ('ami-ihm', 'nsf'):
            filename = f'dicow-{suffix}.jsonl.gz'
        else:
            filename = f'{suffix}.jsonl.gz'
        aligned = root/'data/manifests-diar'/filename
        if not aligned.is_file():
            raise FileNotFoundError(f'Create the full aligned cutset for {suffix} at {aligned}')
        cmd.extend(['--diarization', aligned])
    with (root / 'logs' / (dest.name + '.log')).open('a') as log:
        subprocess.run(cmd, cwd=base, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    verify_run(dest, ref, n, 'dicow-paper', mask)
