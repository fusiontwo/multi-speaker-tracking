"""Run raw paper-decoder evaluations with oracle turns or the aligned meeting predictions."""
import argparse
import json
import os
import subprocess
import time

from dicow_runs import aligned_path, audit_native_ami, base, conditions, native_path, reference_path, restore_noise_inputs, root, verify_run

parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=('oracle', 'aligned-meetings', 'aligned'))
parser.add_argument('--datasets',nargs='+',choices=[c[1] for c in conditions],
                    help='Run only these official splits, in the configured evaluation order.')
parser.add_argument('--wait-inputs',action='store_true',help='Wait for a cutset or WHAM! audio being restored by another process.')
parser.add_argument('--cache-cut-features',action='store_true',help='Reuse identical per-recording input features across adjacent evaluation speakers.')
parser.add_argument('--checkpoint-speaker-batches',action='store_true',help='Resume interrupted native speaker batches within this primary installation.')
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
    dest = native_path(root / 'outputs' / f"dicow-{suffix}-{'diar' if mask else 'oracle'}-ctc")
    if verify_run(dest, ref, n, 'dicow-paper', mask) is not None:
        audit_native_ami(suffix,mask)
        continue
    cmd = [decoder, base / 'recipes/dicow_batches.py', ref, dest, '--expected', str(n),
           '--group-size', '1' if n <= 160 else '32']
    if args.checkpoint_speaker_batches:
        cmd.append('--checkpoint-speaker-batches')
    if args.wait_inputs and suffix.endswith('-both'):
        noise = root/'data/wham-test'
        while not (noise/'manifest.json').is_file():
            time.sleep(45)
        records = json.loads((noise/'manifest.json').read_text())['files']
        while not all((noise/r['file']).is_file() for r in records):
            time.sleep(45)
    restore_noise_inputs(suffix, ref, decoder)
    if mask:
        aligned = aligned_path(suffix)
        while args.wait_inputs and not aligned.is_file():
            time.sleep(45)
        if not aligned.is_file():
            raise FileNotFoundError(f'Create the full aligned cutset for {suffix} at {aligned}')
        cmd.extend(['--diarization', aligned])
    with (root / 'logs' / (dest.name + '.log')).open('a') as log:
        run_env = dict(env,DICOW_CACHE_CUT_FEATURES='1') if args.cache_cut_features else env
        subprocess.run(cmd, cwd=base, env=run_env, stdout=log, stderr=subprocess.STDOUT, check=True)
    assert verify_run(dest, ref, n, 'dicow-paper', mask) is not None
    audit_native_ami(suffix,mask)
    subprocess.run(['python',base/'tools/results.py','--model','dicow'],check=True)
