"""Defer this supplemental reader comparison to the primary decoder when RAM is tight."""
from pathlib import Path
import shutil
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
def ram():
    return int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])*1024
spent=0
while spent<2700 and not (here/'result.json').is_file():
    while ram()<13*2**30 or shutil.disk_usage(here).free<42_500_000_000:
        time.sleep(30)
    start=time.monotonic()
    child=subprocess.Popen([sys.argv[1],'-IB',str(here/'compare.py')])
    pressure=False
    while child.poll() is None:
        if ram()<11.5*2**30 or shutil.disk_usage(here).free<42_200_000_000 or time.monotonic()-start+spent>=2700:
            pressure=True
            child.terminate()
            break
        time.sleep(2)
    child.wait()
    spent+=time.monotonic()-start
    if child.returncode and not pressure:
        raise SystemExit(child.returncode)
