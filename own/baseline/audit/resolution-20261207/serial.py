"""Resume registered comparisons and T1-first training under the existing serial GPU guard."""
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(here.parent/"final-20261206"))
import dispatch

def active(name):
    return subprocess.run(["systemctl","--user","is-active","--quiet",f"baseline-dec05-{name}.service"]).returncode==0

def run(name,minutes,cmd):
    while active(name):
        time.sleep(10)
    _,hi,mx,stop,floor,_=dispatch.spec[name]
    secs=minutes*60
    env=dict(os.environ,BASELINE_SINGLE_WINDOW="1",BASELINE_CUTOFF=(datetime.now().astimezone()+timedelta(seconds=secs+10)).isoformat())
    subprocess.run(["python3","-IB","audit/run-20261205/start_worker.py",name,*map(str,[hi,mx,stop,36,floor,secs]),"gpu",*cmd],cwd=root,env=env,check=True)
    while active(name):
        time.sleep(10)

def main():
    for n in ("spx6","tail6","nemo6"):
        while active(n):
            time.sleep(10)
    if not (here/"nemo-full/B/score.json").exists():
        run("nemo6",60,["bash",str(here/"nemo_full.sh")])
    gpu=[*dispatch.LOCK,"env","TORIO_USE_FFMPEG_VERSION=5","PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
         "OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1",".artifacts/env/spatex-gpu/bin/python","-IB",str(here/"spatex_inverse.py"),"cuda"]
    run("stft6",20,[*gpu,"--groups","1","--amp"])
    run("stft6",20,gpu)
    def gemma_step():
        return json.loads((here.parent/"final-20261206/gemma/commits.jsonl").read_text().splitlines()[-1])["step"]
    # Each lease preserves Adam, sampler and RNG. If a resource guard stops progress,
    # return control to the caller for diagnosis instead of repeatedly starting identical jobs.
    while gemma_step()<11000:
        initial=gemma_step()
        run("gemma6",180,["env","GEMMA_COMPARE_INPUT_STEP=1071",*dispatch.SH("gemma")])
        if gemma_step()==initial:
            return

if __name__=="__main__":
    main()
