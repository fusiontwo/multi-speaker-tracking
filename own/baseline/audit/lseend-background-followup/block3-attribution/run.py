"""Launch three serialized CPU workers within a single resource-limited user unit."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ART=(HERE.parents[2]/".artifacts").resolve()
SPLIT=ART/"outputs/lseend-paperfaithful-20261202"

def convolution(scratch,run):
    command=json.loads((SPLIT/"A/run-dev-S5/command.json").read_bytes())
    env=dict(os.environ,TMPDIR=scratch,MPLCONFIGDIR=scratch+"/mpl",NUMBA_CACHE_DIR=scratch+"/numba",
             XDG_CACHE_HOME=scratch+"/cache")
    subprocess.run([command["command"][4],"-IB",HERE/"conv_control.py","A",scratch,run],cwd=HERE,env=env,check=True)


def main():
    if len(sys.argv)==3 and sys.argv[1]=="--conv-for":
        run=Path(sys.argv[2]).resolve()
        assert run.parent==HERE/"runs" and (run/"A.json").is_file()
        with tempfile.TemporaryDirectory(dir=run) as scratch:
            convolution(scratch,run)
        return
    (HERE/"runs").mkdir(exist_ok=True)
    run=Path(tempfile.mkdtemp(prefix="cpu-",dir=HERE/"runs"))
    lock=subprocess.check_output(["lslocks","--noheadings","-o","MODE,PID,PATH","--notruncate"],text=True)
    entries=[line.strip() for line in lock.splitlines() if line.rstrip().endswith("/large-gpu.lock")]
    processes={}
    for line in entries:
        _,pid,_=line.split(None,2)
        try:
            processes[pid]=Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")
        except FileNotFoundError:
            pass
    with (run/"launch.json").open("x") as f:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),audit_pid=os.getpid(),unit_invocation=os.getenv("INVOCATION_ID"),
                  lock_entries=entries,processes=processes,gpu_measurements=0),f,indent=2)
    print(run,flush=True)
    with tempfile.TemporaryDirectory(dir=run) as scratch:
        env=dict(os.environ,TMPDIR=scratch,MPLCONFIGDIR=scratch+"/mpl",NUMBA_CACHE_DIR=scratch+"/numba",
                 XDG_CACHE_HOME=scratch+"/cache")
        for mode in ("A","B","alternate"):
            if mode=="alternate":
                py=ART/"env/dicow/bin/python"
            else:
                cmd=json.loads((SPLIT/mode/"run-dev-S5/command.json").read_bytes())
                py=Path(cmd["command"][4])
            subprocess.run([py,"-IB",HERE/"measure.py",mode,scratch,run],cwd=HERE,env=env,check=True)
        convolution(scratch,run)
    subprocess.run([sys.executable,"-IB",HERE/"summarize.py",run],check=True)
    print("complete",run,flush=True)

if __name__=="__main__":
    main()
