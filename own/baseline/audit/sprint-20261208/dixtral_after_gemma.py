"""Run Plaza's native CUDA comparison in a free training window or after terminal scoring."""
import hashlib
import json
import os
from pathlib import Path
import queue  # Resolve the standard library module before adding the experiment directories.
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'resolution-20261207'))
MOUNT = Path('/media/yereum/1897C4D00B061E53')
PREFIX = HERE/'dixtral-native-gain.json'
FULL = HERE/'dixtral-full-gain.json'


def worker(full):
    from dixtral_exchange import launch
    weights = ROOT/'.artifacts/models/dixtral'
    for path in weights.glob('model-*.safetensors'):
        assert path.resolve().is_relative_to(MOUNT) and os.statvfs(path).f_flag & os.ST_RDONLY
    assert len(list(weights.glob('model-*.safetensors'))) == 2
    if full:
        assert PREFIX.is_file()
        launch(HERE/'dixtral_full_gain.py', FULL)
    else:
        launch(HERE/'dixtral_gain.py', PREFIX)


def command(full):
    import serial
    # Give just the weight-reading child a read-only view. The trainer and the
    # archival destination keep their original host mounts.
    return [*serial.dispatch.LOCK, 'bwrap','--bind','/','/','--dev-bind','/dev','/dev',
           '--ro-bind',str(MOUNT),str(MOUNT),'--',
           'env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
           str(ROOT/'.artifacts/env/dixtral/bin/python'),'-IB',str(Path(__file__).resolve()),
           '--worker-full' if full else '--worker']


def between_leases(step):
    """The single Gemma controller calls this only after its worker has returned its GPU lease."""
    import serial
    if step < 3508 or step >= 11000 or FULL.exists():
        return
    folder = ROOT/'.artifacts/outputs/dixtral-sprint-rms-20261208'
    folder.mkdir(exist_ok=True, parents=True)
    full = PREFIX.is_file()
    output = FULL if full else PREFIX
    cmd = command(full)
    binding = hashlib.sha256(json.dumps(cmd).encode()).hexdigest()
    marker = folder/f'between-gemma-leases-{binding}.json'
    try:
        with marker.open('x') as stream:
            json.dump(dict(gemma_step=step, started=time.time(), command=cmd), stream)
    except FileExistsError:
        return
    interrupted = serial.run('dix6', 20, cmd)
    print(f'Dixtral bounded window returned at Gemma {step}: interrupted={interrupted}, receipt={output.exists()}',
          flush=True)


def wait_for_gemma():
    import serial
    final = HERE/'gemma-terminal/result.json'
    sys.path.insert(0, str(HERE))
    from finalize_gemma import publish_files
    for full, output in ((False, PREFIX), (True, FULL)):
        while not (output.is_file() or final.is_file()):
            time.sleep(60)
        if not output.is_file():
            evidence = json.loads(final.read_bytes())
            assert serial.gemma_step() == 11000 and evidence['checkpoint']
            serial.resume_receipt('dix6', 20, command(full), output)
        result = json.loads(output.read_bytes())
        if full:
            assert result['diagnostic_counts']['cp_length'] == result['official_counts']['cp_length']
            assert len(result['streams']) == 6
        else:
            assert result['device'] == 'CUDA original'
            assert result['variants']['original']['captured_first100']
            assert all(result['variants'][v]['companion_matches_capture'] for v in ('original', 'matched_level'))
        publish_files([output], 'Record complete Dixtral Plaza gain intervention' if full else
                      'Record native Dixtral Plaza gain intervention')


if __name__ == '__main__':
    if sys.argv[1:] in (['--worker'], ['--worker-full']):
        worker(sys.argv[1] == '--worker-full')
    elif not sys.argv[1:]:
        wait_for_gemma()
    else:
        raise SystemExit('Specify --worker only inside the original CUDA resource lease.')
