"""Resume the public full latency conditions, yielding the GPU after each raw decode."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp
import subprocess

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('channels', nargs='+', choices=('sdm', 'ihm', 'ali-far', 'ali-near', 'nsf-mhm', 'nsf-sc'))
parser.add_argument('--latencies', nargs='+', choices=('30.4', '1.04', '0.64', '0.32'),
                    default=('30.4', '1.04', '0.64', '0.32'))
parser.add_argument('--independent', action='store_true')
parser.add_argument('--stack', choices=('cu13', 'cu12'),
                    help="official dependency stack of the release (pyproject extra): interpreter env/nemotron-official-<stack>, "
                         'outputs nemo-official-<stack>-<channel>-<latency>')
parser.add_argument('--gpu-lock',type=Path,default=root/'large-gpu.lock',help='GPU lease used for raw inference')
parser.add_argument('--cuda-memory-fraction',type=float,help='Bound this raw run when a second lightweight GPU job is already active.')
args = parser.parse_args()
if args.cuda_memory_fraction is not None and not 0 < args.cuda_memory_fraction <= 1:
    parser.error('--cuda-memory-fraction must be positive and at most one')
environment = 'nemotron-independent' if args.independent else 'nemotron'
if args.stack:
    assert not args.independent
    environment = 'nemotron-official-'+args.stack
python = root / 'env' / environment / 'bin/python'
env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1')
for latency in args.latencies:
    for channel in args.channels:
        name = f"nemo-{'independent-' if args.independent else ''}{channel}-{latency}"
        if args.stack:
            name = f'nemo-official-{args.stack}-{channel}-{latency}'
        elif name == 'nemo-sdm-30.4':
            name = 'nemo-sdm-tiled'
        elif name == 'nemo-independent-nsf-mhm-30.4':
            name += '-tiled'
        dest = root / 'outputs' / name
        if (dest / 'score.json').is_file():
            continue
        with args.gpu_lock.open('a') as lock, (dest.parent/('.'+name+'.raw.lock')).open('a') as writer:
            fcntl.flock(lock, fcntl.LOCK_EX)
            fcntl.flock(writer, fcntl.LOCK_EX)
            # Upstream saves its prediction tensor after completing the entire split.
            # Retain an interrupted attempt with no durable predictions before replay.
            if dest.is_dir() and not (dest/'predictions.pt').exists() and not any((dest/'rttm').glob('*.rttm')):
                original_command=dest/'command.json'
                manifest=dest/'audio.jsonl'
                command=json.loads(original_command.read_bytes())
                assert Path(command[0])==python and 'dataset_manifest='+str(manifest) in command
                rows=[json.loads(line) for line in manifest.read_bytes().splitlines()]
                assert rows and all(Path(r['audio_filepath']).is_file() and Path(r['rttm_filepath']).is_file() for r in rows)
                archive_root=root/'outputs/interrupted-nemotron'
                archive_root.mkdir(exist_ok=True)
                previous=Path(mkdtemp(prefix=name+'-',dir=archive_root))
                log=root/'logs'/(name+'.log')
                if log.exists():shutil.copyfile(log,previous/'inference.log')
                dest.rename(previous/'run')
                print('Retained interrupted raw attempt',previous,flush=True)
            if not dest.exists():
                limits = (['--cuda-memory-fraction',str(args.cuda_memory_fraction)]
                          if args.cuda_memory_fraction is not None else [])
                with (root / 'logs' / (name + '.log')).open('a') as log:
                    subprocess.run([python, base / 'recipes/nemotron.py', channel, dest, '--latency',
                                    latency, '--feature-budget', '3000',*limits], stdout=log, stderr=subprocess.STDOUT,
                                   check=True, cwd=base, env=env)
            manifest = dest / 'audio.jsonl'
            rows = [json.loads(line) for line in manifest.read_text().splitlines()]
            expected = {Path(row['audio_filepath']).stem for row in rows}
            count = 160 if channel.startswith('nsf-') else 20 if channel.startswith('ali-') else 16
            assert len(expected) == len(rows) == count
            assert expected == {p.stem for p in (dest / 'rttm').glob('*.rttm')}
        with (dest / '.score.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (dest / 'score.json').is_file():
                with (root / 'logs' / (name + '-score.log')).open('a') as log:
                    subprocess.run([python, base / 'recipes/nemo_score.py', dest], stdout=log,
                                   stderr=subprocess.STDOUT, check=True, cwd=base, env=env)
