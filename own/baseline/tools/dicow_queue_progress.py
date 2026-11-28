"""DiCoW queue progress and measured decode rate (read-only).

    python3 tools/dicow_queue_progress.py [minutes=5]

For every DiCoW run folder touched in the window: recordings scored, speaker batches decoded per minute in the window.
"""
import json
import sys
import time
from pathlib import Path

root = (Path(__file__).resolve().parents[1]/'.artifacts').resolve()
window = 60*float(sys.argv[1] if len(sys.argv) > 1 else 5)
now = time.time()
total = 0
for run in sorted((root/'outputs').glob('dicow-*-native')):
    if now-run.stat().st_mtime > 6*3600 or (run/'score.json').is_file() and now-(run/'score.json').stat().st_mtime > window:
        continue
    stamps = [p.stat().st_mtime for p in run.glob('group-*/speaker-batches/*.npz')]
    recent = sum(now-s <= window for s in stamps)
    if not recent and not (run/'score.json').is_file():
        continue
    done = len(list(run.glob('group-*/attempt-*/completed.json')))
    score = json.loads((run/'score.json').read_bytes())['tcpWER_percent'] if (run/'score.json').is_file() else None
    total += recent
    print(f'{run.name:48s} groups {done:4d}  batches {len(stamps):5d}  last {window/60:.0f} min: {recent/(window/60):6.1f} batches/min'
          + (f'  tcpWER {score:.4f}' if score is not None else ''))
print(f'total {total/(window/60):.1f} batches/min')
