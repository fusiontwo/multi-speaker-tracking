"""One of several interchangeable DiCoW workers: keeps a GPU lease busy with whichever official run is ready.

    DICOW_GPU_LOCK=<lease file> python -u tools/night_dicow_worker.py lsmix-3:oracle libri2-clean:oracle ...

Each item is SPLIT:oracle or SPLIT:diar.  The worker repeatedly takes, in the given order,
  1. the independent-installation run of a condition whose first-installation result is inside the registered tolerance
     (tools/repeat_dicow.py --only, started only when the independent DiariZen turns it needs are complete), otherwise
  2. the first-installation run of a condition that has no result yet (tools/run_dicow_primary.py),
and skips anything another worker holds.  A condition outside tolerance in the first installation is never repeated.
The commands, inputs and checks are those of tools/night_dicow_queue.py; only the order of work differs.
"""
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dicow_runs import base, conditions, direct_run, native_path, reference_path, root, verify_run

TOLERANCE = 0.10  # registered in PROTOCOL.md for tcpWER
MINIMUM_FREE_BYTES = 600 * 2**20
published = {c[1]: dict(oracle=c[3], diar=c[4], count=c[2], stem=c[5]) for c in conditions}
items = sys.argv[1:]
assert items and all(i.split(':')[0] in published and i.split(':')[1] in ('oracle', 'diar') for i in items)
lease = Path(os.environ.get('DICOW_GPU_LOCK') or root/'large-gpu.lock')
name = lease.stem
first_score = {}


def folders(item):
    split, kind = item.split(':')
    mask = kind == 'diar'
    first = direct_run(split) if mask else native_path(root/'outputs'/f'dicow-{split}-oracle-ctc')
    repeat = direct_run(split, True) if mask else native_path(root/'outputs'/f'dicow-independent-{split}-oracle')
    return split, kind, mask, first, repeat


def turns_ready(split):
    if split == 'nsf':
        return (root/'outputs/diarizen-independent-nsf/dscore.txt').is_file()
    return (root/'outputs'/f'dicow-independent-masks-{split}'/'recordings.json').is_file()


def claim(item, installation, folder):
    """Hold a per-run file lock for as long as this worker decodes the run; None if another worker has it."""
    decode = folder/'.decode.lock'
    if decode.exists():
        with decode.open('a') as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return None
    handle = (root/f"dicow-claim-{item.replace(':', '-')}-{installation}.lock").open('a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def pick():
    """(installation, item, lock) for the next run, 'wait' if other workers hold everything left, None when all is done."""
    waiting = False
    for item in items:
        split, kind, mask, first, repeat = folders(item)
        if not (first/'score.json').is_file() or (repeat/'score.json').is_file():
            continue
        if item not in first_score:
            row = published[split]
            first_score[item] = verify_run(first, reference_path(row['stem']), row['count'], 'dicow-paper', mask)
            print(name, item, 'first environment', first_score[item], 'published', row[kind],
                  'inside tolerance' if abs(first_score[item]-row[kind]) <= TOLERANCE else 'outside tolerance: no independent run', flush=True)
        if abs(first_score[item]-published[split][kind]) > TOLERANCE:
            continue
        if mask and not turns_ready(split):
            waiting = True
            continue
        lock = claim(item, 'independent', repeat)
        if lock:
            return 'independent', item, lock
        waiting = True
    for item in items:
        split, kind, mask, first, repeat = folders(item)
        if (first/'score.json').is_file():
            continue
        lock = claim(item, 'first', first)
        if lock:
            return 'first', item, lock
        waiting = True
    return 'wait' if waiting else None


while True:
    job = pick()
    if job is None:
        print(name, 'nothing left', flush=True)
        break
    if job == 'wait' or shutil.disk_usage(root).free < MINIMUM_FREE_BYTES:
        time.sleep(60)
        continue
    installation, item, lock = job
    split, kind, mask, first, repeat = folders(item)
    print(name, item, installation, 'run started', time.strftime('%H:%M:%S'), flush=True)
    if installation == 'first':
        subprocess.run([sys.executable, '-u', str(base/'tools/run_dicow_primary.py'), 'predicted' if mask else 'oracle',
                        '--datasets', split, '--cache-cut-features', '--wait-inputs', '--checkpoint-speaker-batches'],
                       cwd=base, env=dict(os.environ, DICOW_COMPACT_CTC='1'), check=True)
    else:
        subprocess.run([sys.executable, '-u', str(base/'tools/repeat_dicow.py'), '--only', item], cwd=base,
                       env=dict(os.environ, DICOW_COMPACT_CTC='1', DICOW_CACHE_CUT_FEATURES='1',
                                DICOW_REPEAT_LOCK=f'dicow-repeat-{name}.lock'), check=True)
    print(name, item, installation, 'run complete', time.strftime('%H:%M:%S'), flush=True)
    lock.close()
