"""Execute all five trials per test observation, yielding the shared GPU between completed trials."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
TABLES = {2:(2,4), 4:(2,2), 5:(2,3), 7:(3,4)}


def process_start(pid):
    if pid is None:
        return None
    try:
        fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except FileNotFoundError:
        return None


def restored_roster(speakers):
    member = f'data/arraydps/merl-{speakers}mix-test/manifest.json'
    evidence = BASE/'evidence'
    entry, = (r for r in json.loads((evidence/'execution-members.json').read_bytes()) if r['member']==member)
    with tarfile.open(evidence/entry.get('archive','execution.tar.gz')) as archive:
        raw = archive.extractfile(member).read()
    assert hashlib.sha256(raw).hexdigest() == entry['archived_sha256'] == entry['raw_sha256']
    roster = json.loads(raw)
    assert len(roster) == len({row['id'] for row in roster}) == 3000
    assert all(r['index']==i and r['speakers']==speakers for i,r in enumerate(roster))
    return roster


def trial_seed(speakers, channels, index, trial, independent):
    return speakers*100_000_000 + channels*100_000 + index*5 + trial + int(independent)*1_000_000_000


def verified(folder, row, channels, seed, run_protocol=None):
    with (folder / 'recordings.json').open() as f:
        receipt = json.load(f)
    assert receipt['seed'] == seed and receipt['channels'] == list(range(1,channels+1)) and receipt['steps'] == 400
    assert receipt['mixture_sha256'] == row['files']['mix']['sha256'] and receipt['frames'] == row['files']['mix']['frames']
    if run_protocol is not None:
        if receipt['executable'] != run_protocol['executable']:
            raise ValueError(f"Wrong inference environment for {folder}")
        if (row['speakers'], channels) != TABLES[run_protocol['table']] or channels != run_protocol['channels']:
            raise ValueError(f"Wrong microphone or source configuration for {folder}")
        paper_settings = dict(guidance='paper C.2 equations 57 and 58', sample_rate=8000,
                              sigma_min=1e-6, sigma_max=0.8, rho=10, churn=30, hop_length=64,
                              ref_guidance=1.3, ref_guidance_steps=200, initialized_filter_steps=100, iva_rescale=False)
        if any(receipt[key] != value for key,value in paper_settings.items()):
            raise ValueError(f"Wrong diffusion or guidance settings for {folder}")
        if receipt.get('release_readme') or receipt.get('deterministic_algorithms') or receipt.get('reference_snr_gate') is not None:
            raise ValueError(f"Diagnostic inference settings in {folder}")
    import numpy as np
    with np.load(folder / 'reference_channel.npz') as archive:
        estimates = archive['estimates']
    assert estimates.shape == (row['speakers'], receipt['frames']) and hashlib.sha256(estimates.tobytes()).hexdigest() == receipt['estimates_sha256']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--table', type=int, choices=TABLES, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--independent', action='store_true')
    parser.add_argument('--profile-first-new-trial', action='store_true', help='Instrument the first unfinished 400-step trial of this invocation.')
    parser.add_argument('--profile-first-operators', action='store_true', help='Include host operator measurements in the first unfinished trial.')
    parser.add_argument('--first-trial-only', action='store_true', help='Generate only index 0, trial 0 before the full sweep.')
    parser.add_argument('--while-process', type=int, help='Yield between trials when the colocated process exits.')
    parser.add_argument('--first-observation-only', action='store_true', help='Execute all five trials of the first full recording.')
    parser.add_argument('--through-index', type=int, choices=range(3000), metavar='0..2999',
                        help='Stop after verifying all five trials at this inclusive test index.')
    parser.add_argument('--gpu-lock', type=Path, default=ROOT/'large-gpu.lock')
    parser.add_argument('--cuda-memory-fraction', type=float)
    parser.add_argument('--verify-restored-inputs', action='store_true',
                        help='Compare each restored raw observation to the verified full manifest of this clean rebuild before decoding it.')
    args = parser.parse_args()
    speakers, channels = TABLES[args.table]
    host_start = process_start(args.while_process)

    def host_ended():
        return args.while_process is not None and (host_start is None or process_start(args.while_process) != host_start)

    expected = restored_roster(speakers) if args.verify_restored_inputs else None
    data = ROOT / f'data/arraydps/merl-{speakers}mix-test'
    args.output.mkdir(parents=True, exist_ok=True)
    run = dict(table=args.table, speakers=speakers, channels=channels, independent=args.independent,
               executable=str(args.python), corpus='MERL spatial WSJ0 test, min, 8 kHz, reverb', mixtures=3000, trials=5,
               paper='2505.05657v3', checkpoint_sha256=json.loads((BASE/'locks/direct.json').read_text())['arraydps/model_ckpt.pt']['sha256'])
    with (ROOT/'models/arraydps/model_ckpt.pt').open('rb') as checkpoint:
        assert hashlib.file_digest(checkpoint, 'sha256').hexdigest() == run['checkpoint_sha256']
    protocol = args.output / 'protocol.json'
    if protocol.is_file():
        assert json.loads(protocol.read_text()) == run
    else:
        protocol.write_text(json.dumps(run, indent=2)+'\n')
    with (args.output / 'run.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        for i in range(3000):
            recording = data / f'{i:04d}'
            while not (recording / 'manifest.json').is_file():
                time.sleep(30)
            row = json.loads((recording / 'manifest.json').read_text())
            assert row['index'] == i and row['speakers'] == speakers
            if expected is not None:
                assert row == expected[i], f'Original source, RIR, mixture or reference changed for {i}'
                for audio in row['files'].values():
                    with (recording/audio['file']).open('rb') as stream:
                        assert hashlib.file_digest(stream, 'sha256').hexdigest() == audio['sha256']
            target = args.output / f'{i:04d}'
            target.mkdir(exist_ok=True)
            for trial in range(5):
                seed = trial_seed(speakers,channels,i,trial,args.independent)
                complete = target / f'trial{trial}'
                if complete.is_dir():
                    verified(complete, row, channels, seed, run)
                    if args.first_trial_only:
                        return
                    continue
                if host_ended():
                    print('Colocated process finished. Verified trials have been saved.',flush=True)
                    return
                # Write only when the filesystem can accommodate the measured signal, keeping completed outputs intact.
                estimated_bytes = row['files']['mix']['frames']*speakers*4 + (1<<20)
                while shutil.disk_usage(target).free < estimated_bytes:
                    print('Waiting for output space', target, flush=True)
                    time.sleep(60)
                with tempfile.TemporaryDirectory(dir=target, prefix=f'.trial{trial}-') as tmp:
                    produced = Path(tmp)/'prediction'
                    cmd = [str(args.python), '-u', str(BASE/'recipes/arraydps_spatial.py'),
                           str(recording/'mix.flac'), str(produced), '--speakers', str(speakers), '--channels',
                           *map(str,range(1,channels+1)), '--device', 'cuda', '--seed', str(seed)]
                    if args.profile_first_new_trial:
                        cmd.append('--profile-steps')
                    if args.profile_first_operators:
                        cmd.append('--profile-operators')
                    log = target / f'trial{trial}.log'
                    if args.cuda_memory_fraction is not None:
                        cmd.extend(['--cuda-memory-fraction', str(args.cuda_memory_fraction)])
                    with args.gpu_lock.open('a') as gpu, log.open('a') as stream:
                        fcntl.flock(gpu, fcntl.LOCK_EX)
                        if host_ended():
                            print('The colocated process exited while this trial waited. Verified trials have been saved.',flush=True)
                            return
                        if args.gpu_lock.resolve()==ROOT/'large-gpu.lock':
                            cmd=[str(args.python),str(BASE/'recipes/scheduled_gpu.py'),*cmd]
                        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True,
                                       env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
                    verified(produced, row, channels, seed, run)
                    produced.rename(complete)
                    args.profile_first_new_trial=False
                    args.profile_first_operators=False
                print(i,trial,'completed',flush=True)
                if args.first_trial_only:
                    return
            if args.first_observation_only or (args.through_index == i and i < 2999):
                return
    (args.output/'completed.json').write_text(json.dumps(run)+'\n')


if __name__ == '__main__':
    main()
