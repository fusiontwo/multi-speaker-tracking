"""Run raw TS-ASR evaluations with oracle or direct DiariZen RTTM speaker IDs."""
import argparse
import json
import os
import subprocess
import time

from dicow_runs import audit_native_ami, base, conditions, direct_run, native_path, predicted_path, reference_path, restore_noise_inputs, root, verify_run

parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=('oracle', 'predicted', 'aligned-meetings', 'aligned'),
                    help='Use predicted for the public EMMA direct-RTTM pathway. Older aligned modes are accepted for existing launchers.')
parser.add_argument('--datasets',nargs='+',choices=[c[1] for c in conditions],
                    help='Run only these official splits, in the configured evaluation order.')
parser.add_argument('--wait-inputs',action='store_true',help='Wait for a cutset or WHAM! audio being restored by another process.')
parser.add_argument('--cache-cut-features',action='store_true',help='Reuse identical per-recording input features across adjacent evaluation speakers.')
parser.add_argument('--checkpoint-speaker-batches',action='store_true',help='Resume interrupted native speaker batches within this primary installation.')
parser.add_argument('--prepare-predicted-inputs-only',action='store_true',help='Convert the verified raw-run RTTMs with the official manifest tool and exit before decoding.')
args = parser.parse_args()
mask = args.mode != 'oracle'
if args.prepare_predicted_inputs_only and not mask:
    parser.error('--prepare-predicted-inputs-only requires predicted speaker turns')
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1')
decoder = root / 'env/dicow-paper/bin/python'
for _, suffix, n, _, _, stem in conditions:
    if args.datasets and suffix not in args.datasets:
        continue
    if args.mode == 'aligned-meetings' and suffix not in ('ami-ihm', 'nsf'):
        continue
    ref = reference_path(stem)
    dest = direct_run(suffix) if mask else native_path(root / 'outputs' / f"dicow-{suffix}-oracle-ctc")
    if not args.prepare_predicted_inputs_only and verify_run(dest, ref, n, 'dicow-paper', mask) is not None:
        audit_native_ami(suffix,mask,direct=mask)
        continue
    cmd = [decoder, base / 'recipes/dicow_batches.py', ref, dest, '--expected', str(n),
           '--group-size', '1' if n <= 160 else '32']
    if mask and suffix in ('ami-sdm','ami-ihm'):
        cmd.append('--whole-benchmark-lease')
    if args.checkpoint_speaker_batches:
        cmd.append('--checkpoint-speaker-batches')
    if args.wait_inputs and suffix.endswith('-both'):
        noise = root/'data/wham-test'
        while not (noise/'manifest.json').is_file():
            time.sleep(45)
        records = json.loads((noise/'manifest.json').read_text())['files']
        while not all((noise/r['file']).is_file() for r in records):
            time.sleep(45)
    if not args.prepare_predicted_inputs_only:
        restore_noise_inputs(suffix, ref, decoder)
    if mask:
        frontends = {'ami-sdm': ('diarizen-gpu-batch4-sdm', 'sdm_'),
                     'ami-ihm': ('diarizen-dicow-ihm', 'ihm-mix_'), 'nsf': ('diarizen-nsf', 'sdm_')}
        source,prefix=frontends.get(suffix,('dicow-masks-'+suffix,''))
        directory=root/'outputs'/source
        roster=directory/'recordings.json'
        while args.wait_inputs and (not roster.is_file() or len(json.loads(roster.read_bytes()))!=n):
            time.sleep(45)
        predicted=predicted_path(suffix)
        subprocess.run([decoder,base/'recipes/dicow_diar_manifest.py',ref,directory,predicted,'--prefix',prefix],env=env,check=True)
        if args.prepare_predicted_inputs_only:
            continue
        cmd.extend(['--diarization', predicted])
    with (root / 'logs' / (dest.name + '.log')).open('a') as log:
        run_env = dict(env,DICOW_CACHE_CUT_FEATURES='1') if args.cache_cut_features else env
        subprocess.run(cmd, cwd=base, env=run_env, stdout=log, stderr=subprocess.STDOUT, check=True)
    assert verify_run(dest, ref, n, 'dicow-paper', mask) is not None
    audit_native_ami(suffix,mask,direct=mask)
    subprocess.run(['python',base/'tools/results.py','--model','dicow'],check=True)
