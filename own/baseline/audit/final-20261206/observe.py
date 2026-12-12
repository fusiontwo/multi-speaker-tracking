"""Record actual worker intervals and committed checkpoints with a fixed wall deadline."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
END=datetime.fromisoformat('2026-12-07T04:15:11+09:00').timestamp()
MATCH=ROOT/'.artifacts/outputs/spatex-fixed4-single-radial-20261203/matched-supervision'
ids={}
last=None
next_host=0
with (HERE/'events.jsonl').open('a', buffering=1) as log:
    def emit(kind,**kw):
        print(json.dumps(dict(at=time.time(),event=kind,**kw)),file=log)
    while time.time()<END:
        for f in MATCH.glob('*/*/progress.json'):
            if f.parent.name=='one':continue
            try:
                r=json.loads(f.read_bytes())
                key=str(f.parent.relative_to(MATCH))
                if ids.get(key)!=r['global_step']:
                    emit('spx-commit-observed',arm_stage=key,**r)
                    ids[key]=r['global_step']
                if r['stage_step'] in (128,384,768,1280,1896) and f.parent.name in ('four','levels','natural'):
                    link=HERE/'spx-endpoints'/key/f"{r['stage_step']}.pt"
                    if not link.exists():
                        link.parent.mkdir(parents=True,exist_ok=True)
                        os.link(f.parent/'checkpoint.pt',link)
            except FileNotFoundError:
                pass
        if time.time()>=next_host:
            host={k:int(v.split()[0])*1024 for k,v in (l.split(':',1) for l in Path('/proc/meminfo').read_text().splitlines()) if k in ('MemAvailable','SwapFree')}
            fs=os.statvfs(ROOT)
            host.update(disk_free=fs.f_bavail*fs.f_frsize,psi=Path('/proc/pressure/memory').read_text().splitlines()[-1])
            clients=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True)
            emit('host',**host,compute=clients.stdout.strip(),query_rc=clients.returncode)
            next_host=time.time()+30
        time.sleep(1)
