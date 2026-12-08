"""Run the Plaza gain comparison on the original CUDA path after Gemma's terminal evaluation."""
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
OUTPUT = HERE/'dixtral-native-gain.json'


def worker():
    from dixtral_exchange import launch
    weights = ROOT/'.artifacts/models/dixtral'
    for path in weights.glob('model-*.safetensors'):
        assert path.resolve().is_relative_to(MOUNT) and os.statvfs(path).f_flag & os.ST_RDONLY
    assert len(list(weights.glob('model-*.safetensors'))) == 2
    launch(HERE/'dixtral_gain.py', OUTPUT)


def wait_for_gemma():
    import serial
    final = HERE/'gemma-terminal/result.json'
    while not final.is_file():
        time.sleep(60)
    evidence = json.loads(final.read_bytes())
    assert serial.gemma_step() == 11000 and evidence['checkpoint']
    # Give just the weight-reading child a read-only view. The trainer and the
    # archival destination keep their original host mounts.
    cmd = [*serial.dispatch.LOCK, 'bwrap','--bind','/','/','--ro-bind',str(MOUNT),str(MOUNT),'--',
           'env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
           str(ROOT/'.artifacts/env/dixtral/bin/python'),'-IB',str(Path(__file__).resolve()),'--worker']
    serial.resume_receipt('dix6', 20, cmd, OUTPUT)
    result = json.loads(OUTPUT.read_bytes())
    assert result['device'] == 'CUDA original'
    assert result['variants']['original']['captured_first100']
    assert all(result['variants'][v]['companion_matches_capture'] for v in ('original', 'matched_level'))
    sys.path.insert(0, str(HERE))
    from finalize_gemma import publish_files
    publish_files([OUTPUT], 'Record native Dixtral Plaza gain intervention')


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        worker()
    elif not sys.argv[1:]:
        wait_for_gemma()
    else:
        raise SystemExit('Specify --worker only inside the original CUDA resource lease.')
