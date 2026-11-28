"""Nemotron re-evaluation in the release's pinned stacks (PROTOCOL.md "Nemotron official dependency stack").

    python -u tools/night_nemo_official.py first  sdm:1.04 sdm:0.64 ...   # env/nemotron-official-cu13
    python -u tools/night_nemo_official.py repeat sdm:30.4 sdm:1.04 ...   # env/nemotron-official-cu12

Each item is CHANNEL:LATENCY.  Both modes call tools/run_nemo_latencies.py --stack, i.e. recipes/nemotron.py (the official
e2e_diarize_speech.py with the card's arguments) and recipes/nemo_score.py, then refresh the result tables.  `repeat` starts
an item only after the first-stack result exists and every card metric of the condition is inside the registered tolerance.
GPU lease: NEMO_GPU_LOCK (default large-gpu.lock).
"""
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
dataset = {'sdm': 'AMI Test SDM', 'ihm': 'AMI Test MHM', 'ali-far': 'AliMeeting Test Far', 'ali-near': 'AliMeeting Test Near',
           'nsf-sc': 'NOTSOFAR1 SC', 'nsf-mhm': 'NOTSOFAR1 MHM'}
mode, items = sys.argv[1], sys.argv[2:]
assert mode in ('first', 'repeat') and items and all(i.split(':')[0] in dataset for i in items)
lock = os.environ.get('NEMO_GPU_LOCK') or str(root/'large-gpu.lock')


def run(channel, latency, stack):
    subprocess.run([sys.executable, '-u', str(base/'tools/run_nemo_latencies.py'), channel, '--latencies', latency, '--stack', stack,
                    '--gpu-lock', lock], cwd=base, check=True)
    subprocess.run([sys.executable, str(base/'tools/results.py'), '--model', 'nemotron'], cwd=base, check=True, stdout=subprocess.DEVNULL)


def first_inside(channel, latency):
    """True / False once the first official stack has scored the condition, None before."""
    if not (root/'outputs'/f'nemo-official-cu13-{channel}-{latency}'/'score.json').is_file():
        return None
    with (base/'master_evaluation.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['model'] == 'nemotron' and r['dataset'] == dataset[channel]
                and r['evaluation_condition'].split()[0] == latency]
    assert rows and all(r['environment_a_score'] for r in rows)
    return all(r['within_tolerance_a'] == 'True' for r in rows)


if mode == 'first':
    for item in items:
        channel, latency = item.split(':')
        run(channel, latency, 'cu13')
        print(item, 'first official stack inside tolerance:', first_inside(channel, latency), time.strftime('%H:%M:%S'), flush=True)
    raise SystemExit(0)
pending = list(items)
while pending:
    progressed = False
    for item in list(pending):
        channel, latency = item.split(':')
        state = first_inside(channel, latency)
        if state is None:
            continue
        pending.remove(item)
        if not state:
            print(item, 'first official stack outside tolerance: second stack not run', flush=True)
            continue
        run(channel, latency, 'cu12')
        print(item, 'second official stack complete', time.strftime('%H:%M:%S'), flush=True)
        progressed = True
        break
    if not progressed and pending:
        time.sleep(60)
