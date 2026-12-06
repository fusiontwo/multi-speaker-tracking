"""Refresh the cross-installation verdict when an independent speaker receipt arrives."""
from pathlib import Path
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
root = here.parents[2]
script = here.parent / 'status.py'
previous = None
while True:
    receipts = tuple(sorted((p.name, p.stat().st_mtime_ns) for p in (here / 'speakers').glob('nsf-*.json')))
    if receipts != previous:
        subprocess.run([sys.executable, '-B', str(script)], check=True, cwd=root)
        previous = receipts
    if len(receipts) == 4:
        break
    time.sleep(60)
