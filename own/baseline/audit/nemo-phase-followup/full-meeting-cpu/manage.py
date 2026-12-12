"""Bounded sequential measurement. Each invocation retains a fresh attempt."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback

HERE = Path(__file__).resolve().parent
PYTHON = HERE.parents[2]/".artifacts/env/nemotron-official-cu13/bin/python"


def status(folder,**fields):
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    data=json.dumps(dict(updated_utc=stamp,attempt=folder.name,**fields),indent=2)+"\n"
    for dest in (folder/"status.json", HERE/"status.json"):
        tmp=dest.with_suffix(".pending")
        tmp.write_text(data)
        tmp.replace(dest)


def launch(root,arm,dtype,mode):
    out=root/(f"preflight-{dtype}" if mode=="preflight" else arm)
    out.mkdir()
    status(root,state="running",arm=arm,dtype=dtype,phase=mode,work=str(out.relative_to(HERE)))
    with tempfile.TemporaryDirectory(dir=out) as temp:
        tmp=Path(temp)
        env=dict(os.environ,TMPDIR=temp)
        for k in ("XDG_CACHE_HOME","MPLCONFIGDIR","NUMBA_CACHE_DIR","HF_HOME","TORCH_HOME","NEMO_CACHE_DIR"):
            env[k]=str(tmp/k)
            (tmp/k).mkdir()
        with (out/"worker.log").open("w") as log:
            subprocess.run([PYTHON,"-IBu",HERE/"worker.py",out,arm,dtype,mode],cwd=tmp,env=env,
                           stdout=log,stderr=subprocess.STDOUT,timeout=600 if mode=="preflight" else 21600,check=True)
    return json.loads((out/"result.json").read_bytes())


def main():
    with (HERE/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        root=Path(tempfile.mkdtemp(prefix="attempt-",dir=HERE))
        try:
            free=shutil.disk_usage(HERE).free
            # 20 GB reserve, 1 GB scratch/evidence, 13 hours of possible concurrent PCM capture.
            required=21_000_000_000+13*3600*1_024_000
            (root/"disk.json").write_text(json.dumps(dict(free=free,required=required))+"\n")
            assert free>=required
            b=launch(root,"official","bf16","preflight")
            dtype="bf16"
            if b["outcome"]=="bf16_dtype_failure":
                dtype="fp32"
                b=launch(root,"official",dtype,"preflight")
            assert b["outcome"]=="complete" and b["score"]["converter_completed"]
            for arm in ("official","lean"):
                r=launch(root,arm,dtype,"full")
                assert r["outcome"]=="complete" and r["sample_lengths"]==[41120000]
            status(root,state="comparing")
            subprocess.run([PYTHON,"-IB",HERE/"compare.py",root],check=True,timeout=600)
            status(root,state="complete",result=str((root/"comparison.json").relative_to(HERE)))
        except BaseException:
            status(root,state="failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main()
