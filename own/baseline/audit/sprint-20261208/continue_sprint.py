"""Continue the sprint's pending jobs using their existing disk and GPU resource policies."""
import argparse
from pathlib import Path
import queue  # Resolve the standard library before adding archived experiment directories.
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TERMINAL = HERE / 'gemma-terminal/result.json'
SPATEX = ROOT / '.artifacts/env/spatex-train-gpu/bin/python'


def disk():
    python = ROOT / '.artifacts/env/dixtral-gpu/bin/python'
    releases = HERE / 'move_closed_releases.py'
    jobs = [('lseend-wavs', [HERE/'move_lseend_wavs.py', 'move'])]
    jobs.extend((kind, [releases, kind, 'move']) for kind in
                ('granite', 'alimeeting-far', 'ava-videos', 'locata-research'))
    for name, args in jobs:
        while not TERMINAL.exists() and not (HERE/f'{name}-move.json').exists():
            if shutil.disk_usage(ROOT).free < 52_000_000_000:
                subprocess.run(['ionice','-c3','nice','-n','15','taskset','-c','2,3','env',
                                'CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                                str(python),'-IB',*map(str,args)], cwd=ROOT, check=True)
            else:
                time.sleep(45)


def controls():
    while not TERMINAL.exists():
        time.sleep(30)
    sys.path.insert(0, str(HERE.parent/'resolution-20261207'))
    import serial
    receipt = HERE/'spatex-backward-scale-cuda.json'
    command = [*serial.dispatch.LOCK,'taskset','-c','4,5','env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
               'CUBLAS_WORKSPACE_CONFIG=:4096:8','PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
               str(SPATEX),'-IB',str(HERE/'spatex_backward_scale.py'),'cuda']
    serial.resume_receipt('spx6', 20, command, receipt)
    if not (HERE/'dixtral-encoder-exchange.json').exists():
        subprocess.run([sys.executable,'-IB',str(HERE/'dixtral_encoder_exchange.py'),'--after-gemma'], check=True)
    cpu = HERE/'spatex-backward-scale-cpu.json'
    unit = 'baseline-fixed-native-cpu-1204.service'
    def running():
        state = subprocess.run(['systemctl','--user','show',unit,'--property=ActiveState','--value'],
                               text=True, capture_output=True)
        return state.stdout.strip() in ('active', 'activating', 'deactivating', 'reloading')
    if not cpu.exists() and not running():
        subprocess.run(['bash','audit/completion-20261203/resources/bound.sh','fixed-native-cpu','9','11','9.8',
                        '--start-ram','39','--floor','28','--','taskset','-c','8,9','env','CUDA_VISIBLE_DEVICES=',
                        'MALLOC_ARENA_MAX=2','MALLOC_TRIM_THRESHOLD_=131072','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
                        str(SPATEX),'-IB',str(HERE/'spatex_backward_scale.py'),'cpu'], cwd=ROOT, check=True)

    while running():
        time.sleep(15)
    if not cpu.is_file():
        raise RuntimeError(f'{unit} exited before it wrote {cpu}')


def amp_continuation():
    while not (HERE/'spatex-backward-scale-cpu.json').exists() or not (HERE/'dixtral-encoder-exchange.json').exists():
        time.sleep(15)
    sys.path.insert(0,str(HERE.parent/'resolution-20261207'))
    import serial
    command = [*serial.dispatch.LOCK,'taskset','-c','4,5','env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
               'CUBLAS_WORKSPACE_CONFIG=:4096:8','PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
               str(SPATEX),'-IB',str(HERE/'spatex_amp_continuation.py')]
    serial.resume_receipt('spx6',20,command,HERE/'spatex-amp-continuation.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', choices=('disk', 'controls', 'amp'))
    {'disk': disk, 'controls': controls, 'amp': amp_continuation}[parser.parse_args().job]()
