"""Commit all three natural-level checkpoints before evaluating any held-out scene."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matched import ARMS, INTERVALS
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'tools/spatex_fixed4_compat'))
from gate4_resume import write_json


def select(folder, stop):
    if stop not in INTERVALS:
        raise ValueError('Unknown matched-training interval')
    receipts = {}
    for arm in ARMS:
        path = folder / arm / 'natural' / f'eval-{stop}.json'
        row = json.loads(path.read_bytes())
        if (row['step'], row['binding']['arm'], row['binding']['stage']) != (stop, arm, 'natural'):
            raise ValueError('Mismatched endpoint')
        receipts[arm] = row
    if not receipts['single']['development_passed'] and stop != INTERVALS[-1]:
        return False
    selected = {}
    for arm, row in receipts.items():
        with (folder / arm / 'natural/checkpoint.pt').open('rb') as f:
            selected[arm] = hashlib.file_digest(f, 'sha256').hexdigest()
        if selected[arm] != row['checkpoint_sha']:
            raise ValueError('Natural evaluation and model checkpoint differ')
    decision = dict(step=stop, checkpoints=selected, rule='first passing development interval or final planned interval')
    path = folder / 'holdout-selection.json'
    if path.exists():
        if json.loads(path.read_bytes()) != decision:
            raise ValueError('The independent holdout already has a different endpoint')
    else:
        write_json(path, decision)
    return True


if __name__ == '__main__':
    sys.exit(0 if select(Path(sys.argv[1]), int(sys.argv[2])) else 3)
