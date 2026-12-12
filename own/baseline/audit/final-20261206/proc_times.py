"""Capture model entry/exit timestamps inside this run's worker cgroups."""
from datetime import datetime
import json
import os
import subprocess
from pathlib import Path
import time
here=Path(__file__).resolve().parent
slice_path=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
parent=slice_path.parent
names={'spx6','phase6','pfix6','pgate6','prot6','spgate6','gemma6','tail6','stft6','nemo6','dix6','c1','c2','fixed-shared-objective'}
deadline=datetime.fromisoformat('2026-12-07T04:05:11+09:00').timestamp()
seen={}
pressure_stops=set()
hz=os.sysconf('SC_CLK_TCK')
with (here/'processes.jsonl').open('a',buffering=1) as log:
    while time.time()<deadline:
        current={}
        for name in names:
            path=parent/f'baseline-dec05-{name}.service/cgroup.procs'
            try:pids=path.read_text().split()
            except FileNotFoundError:continue
            for pid in pids:
                try:
                    folder=Path('/proc',pid)
                    args=folder.joinpath('cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
                    stat=folder.joinpath('stat').read_text().rsplit(')',1)[1].split()
                    if not args or 'python' not in Path(args[0]).name or any(x.endswith('bounded.py') for x in args):continue
                    absolute=time.time()-time.clock_gettime(time.CLOCK_BOOTTIME)+int(stat[19])/hz
                    key=name,pid
                    current[key]=(args,absolute)
                    if key not in seen:
                        print(json.dumps(dict(kind='process-start',job=name,pid=pid,args=args,at=absolute,observed=time.time())),file=log)
                except (FileNotFoundError,ProcessLookupError,IndexError):continue
        for name,pid in seen.keys()-current.keys():
            print(json.dumps(dict(kind='exit-observed',job=name,pid=pid,at=time.time())),file=log)
        pressure=float(next(v for v in Path('/proc/pressure/memory').read_text().splitlines() if v.startswith('full ')).split()[1].split('=')[1])
        if pressure>=.1:
            for job in {name for name,pid in current}:
                signature=(job,tuple(sorted(pid for name,pid in current if name==job)))
                if signature in pressure_stops:continue
                pressure_stops.add(signature)
                unit='baseline-dec05-'+job+'.service'
                state=subprocess.run(['systemctl','--user','is-active',unit],capture_output=True,text=True)
                if state.stdout.strip()!='active':continue
                stamp=time.time()
                subprocess.run(['systemctl','--user','stop','--no-block',unit],check=True)
                print(json.dumps(dict(kind='full-psi-stop',job=job,at=stamp,full_psi10=pressure,pids=signature[1])),file=log)
        seen=current
        time.sleep(1)
