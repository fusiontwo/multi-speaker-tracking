"""Collect device telemetry only when an identified benchmark owns a live CUDA context."""
import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import subprocess
import time

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()

def query(selection, fields):
    value=subprocess.check_output(['nvidia-smi',f'--query-{selection}='+','.join(fields),'--format=csv,noheader,nounits'],text=True)
    return [[v.strip() for v in row] for row in csv.reader(io.StringIO(value)) if row]

def sample():
    apps=query('compute-apps',['pid','gpu_uuid','used_gpu_memory'])
    boards={row[0]:row[1:] for row in query('gpu',['uuid','name','utilization.gpu','memory.used'])}
    observed=[]
    for pid,uid,mem in apps:
        try:
            cmd=Path('/proc',pid,'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
        exe=Path(cmd[0].decode(errors='replace'))
        if not exe.is_relative_to(root/'env'): continue
        environment=exe.relative_to(root/'env').parts[0]
        if not environment.startswith(('dicow','arraydps')): continue
        name,utility,total=boards[uid]
        observed.append(dict(utc=datetime.now(timezone.utc).isoformat(),pid=int(pid),environment=environment,
                        gpu=name,uuid=uid,board_utilization_percent=int(utility),board_memory_MiB=int(total),
                        process_memory_MiB=int(mem),compute_contexts=sum(r[1]==uid for r in apps)))
    return observed

def main():
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();assert a.seconds>0
    until=time.monotonic()+a.seconds
    with a.output.open('x',buffering=1) as out:
        while time.monotonic()<until:
            for row in sample(): out.write(json.dumps(row)+'\n')
            time.sleep(1)

if __name__=='__main__':
    main()
