"""Run DiCoW official conditions in a fixed order, the independent installation only after the first is inside tolerance.

    python -u tools/night_dicow_queue.py first  lsmix-2:diar lsmix-3:oracle
    python -u tools/night_dicow_queue.py repeat lsmix-2:diar lsmix-3:oracle

Each item is SPLIT:oracle or SPLIT:diar.  `first` runs the primary installation through tools/run_dicow_primary.py.
`repeat` waits for each first result and starts tools/repeat_dicow.py --only for it when the first result is inside the
registered tolerance and the independent DiariZen turns it needs are complete; a condition outside tolerance is not repeated.
The commands, inputs and checks are therefore the ones the unattended units use.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dicow_runs import base, conditions, direct_run, native_path, reference_path, root, verify_run

TOLERANCE = 0.10  # registered in PROTOCOL.md for tcpWER
published = {c[1]: dict(oracle=c[3], diar=c[4], count=c[2], stem=c[5]) for c in conditions}
mode, items = sys.argv[1], sys.argv[2:]
assert mode in ('first', 'repeat') and items
MINIMUM_FREE_BYTES = 600 * 2**20  # one run stores about 100 MB of transcripts and logs; never start one on a nearly full disk


def wait_for_disk(item):
    told = False
    while shutil.disk_usage(root).free < MINIMUM_FREE_BYTES:
        if not told:
            print(item, 'waiting: less than 600 MiB free on the output disk', flush=True)
            told = True
        time.sleep(120)


def first_folder(split, mask):
    return direct_run(split) if mask else native_path(root/'outputs'/f'dicow-{split}-oracle-ctc')


def repeat_folder(split, mask):
    return direct_run(split, True) if mask else native_path(root/'outputs'/f'dicow-independent-{split}-oracle')


def independent_turns_ready(split):
    if split == 'nsf':
        return (root/'outputs/diarizen-independent-nsf/dscore.txt').is_file()
    return (root/'outputs'/f'dicow-independent-masks-{split}'/'recordings.json').is_file()


if mode == 'first':
    for item in items:
        split, kind = item.split(':')
        wait_for_disk(item)
        subprocess.run([sys.executable, '-u', str(base/'tools/run_dicow_primary.py'), 'predicted' if kind == 'diar' else 'oracle',
                        '--datasets', split, '--cache-cut-features', '--wait-inputs', '--checkpoint-speaker-batches'],
                       cwd=base, env=dict(os.environ, DICOW_COMPACT_CTC='1'), check=True)
        row = published[split]
        value = verify_run(first_folder(split, kind == 'diar'), reference_path(row['stem']), row['count'], 'dicow-paper', kind == 'diar')
        print(item, 'first environment', value, 'published', row[kind], flush=True)
    raise SystemExit(0)

pending = list(items)
verified = {}
while pending:
    ran = False
    for item in list(pending):
        split, kind = item.split(':')
        mask = kind == 'diar'
        row = published[split]
        if not (first_folder(split, mask)/'score.json').is_file():
            continue
        if item not in verified:
            verified[item] = verify_run(first_folder(split, mask), reference_path(row['stem']), row['count'], 'dicow-paper', mask)
        value = verified[item]
        if abs(value - row[kind]) > TOLERANCE:
            print(item, 'first environment', value, 'published', row[kind], 'outside tolerance: independent run not started', flush=True)
            pending.remove(item)
            continue
        if (repeat_folder(split, mask)/'score.json').is_file():
            pending.remove(item)
            continue
        if mask and not independent_turns_ready(split):
            continue
        wait_for_disk(item)
        print(item, 'first environment', value, 'published', row[kind], 'inside tolerance: starting the independent run', flush=True)
        subprocess.run([sys.executable, '-u', str(base/'tools/repeat_dicow.py'), '--only', item], cwd=base,
                       env=dict(os.environ, DICOW_COMPACT_CTC='1', DICOW_CACHE_CUT_FEATURES='1'), check=True)
        print(item, 'independent run complete', flush=True)
        pending.remove(item)
        ran = True
        break
    if not ran and pending:
        time.sleep(60)
