"""Safely yield the first Gemma tranche once its committed development evaluation finishes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
d=Path(__file__).resolve().parent
unit='baseline-dec05-gemma6.service'
while subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0:
    if (d/'phase/carry/cursor.json').exists():break
    if (d/'gemma/dev-00032.json').exists():
        group=subprocess.check_output(['systemctl','--user','show','-p','ControlGroup','--value',unit],text=True).strip()
        for pid in (Path('/sys/fs/cgroup')/group.lstrip('/')/'cgroup.procs').read_text().split():
            try:args=Path('/proc',pid,'cmdline').read_bytes().split(b'\0')
            except FileNotFoundError:continue
            if any(arg.endswith(b'/final-20261206/gemma.py') for arg in args):
                os.kill(int(pid),signal.SIGTERM)
                (d/'gemma/initial-tranche-yield.json').write_text(json.dumps(dict(at=time.time(),after_development_step=32)))
        break
    time.sleep(1)
