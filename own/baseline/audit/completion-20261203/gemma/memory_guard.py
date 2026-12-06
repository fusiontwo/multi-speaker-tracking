"""Give the primary DiCoW decoder precedence while the optional CPU Gemma run shares host RAM."""
from pathlib import Path
import json
import subprocess
import sys
import time

GIB=2**30
HERE=Path(__file__).resolve().parent

def available():
    row=next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    return 1024*int(row.split()[1])

def guard(script, args):
    required=20*GIB
    history=HERE/('memory-'+script.stem+'.jsonl')
    def record(**fields):
        with history.open('a') as f:
            print(json.dumps(dict(at=time.time(),**fields)),file=f,flush=True)
    while True:
        while available()<required:
            time.sleep(2)
        initial=available()
        child=subprocess.Popen([sys.executable,'-IB',str(script),'--memory-guarded',*args])
        try:
            while child.poll() is None:
                headroom=available()
                if headroom<12*GIB:
                    record(event='yield_to_primary',available_bytes=headroom,initial_bytes=initial)
                    child.terminate()
                    child.wait()
                    # Retry with the measured deficit in host headroom, or once the primary hold ends.
                    required=initial+(13*GIB-headroom)
                    while available()<required and subprocess.run(
                            ['systemctl','--user','--quiet','is-active','dicow-direct-20261203']).returncode==0:
                        time.sleep(10)
                    required=20*GIB
                    break
                time.sleep(.25)
            else:
                if child.returncode:
                    raise SystemExit(child.returncode)
                return
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
