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
import tempfile
import time

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
TABLES = {2:(2,4), 4:(2,2), 5:(2,3), 7:(3,4)}


def verified(folder, row, channels, seed):
    with (folder / 'recordings.json').open() as f:
        receipt = json.load(f)
    assert receipt['seed'] == seed and receipt['channels'] == list(range(1,channels+1)) and receipt['steps'] == 400
    assert receipt['mixture_sha256'] == row['files']['mix']['sha256'] and receipt['frames'] == row['files']['mix']['frames']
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
    args = parser.parse_args()
    speakers, channels = TABLES[args.table]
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
            target = args.output / f'{i:04d}'
            target.mkdir(exist_ok=True)
            for trial in range(5):
                seed = speakers*100_000_000 + channels*100_000 + i*5 + trial + int(args.independent)*1_000_000_000
                complete = target / f'trial{trial}'
                if complete.is_dir():
                    verified(complete, row, channels, seed)
                    continue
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
                    log = target / f'trial{trial}.log'
                    with (ROOT/'large-gpu.lock').open('a') as gpu, log.open('a') as stream:
                        fcntl.flock(gpu, fcntl.LOCK_EX)
                        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True,
                                       env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
                    verified(produced, row, channels, seed)
                    produced.rename(complete)
                print(i,trial,'completed',flush=True)
    (args.output/'completed.json').write_text(json.dumps(run)+'\n')


if __name__ == '__main__':
    main()
