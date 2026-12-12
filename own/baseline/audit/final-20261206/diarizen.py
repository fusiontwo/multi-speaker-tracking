"""Admit only the unfinished AISHELL meetings, yielding RAM to the GPU worker."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=HERE.parent/'completion-20261203'
sys.path.insert(0,str(OLD/'dicow/recovery'))
import boot_guard
END=datetime.fromisoformat('2026-12-07T04:05:11+09:00').timestamp()
UNIT='baseline-dec05-c1.service'
job=HERE.parent/'diarizen-v2-followup/full-meeting'

def active():
    return subprocess.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode==0

def log(**row):
    with (HERE/'diarizen.jsonl').open('a') as f:
        print(json.dumps(dict(at=time.time(),**row)),file=f)

def compare_count_change(host):
    # This one recording has a change in active-speaker count inside the UEM.
    # Hand over the CPU only after the complete native side and its DER are saved.
    marker=job/'L_R003S01C02/release/score.json'
    done=HERE/'community/02631.json'
    receipt=HERE/'community-count-handoff.json'
    if done.exists() or not marker.is_file() or receipt.exists() or time.time()>END-240:return False
    if not boot_guard.allow(host):return False
    if any(subprocess.run(['systemctl','--user','is-active','--quiet','baseline-dec05-'+other]).returncode==0 for other in ('c2','fixed-shared-objective')):
        return False
    if active():subprocess.run(['systemctl','--user','stop',UNIT],check=True)
    args=['taskset','-c','8,9','env','OMP_NUM_THREADS=2','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
          'CUDA_VISIBLE_DEVICES=','PYANNOTE_METRICS_ENABLED=0','HF_HUB_OFFLINE=1',
          '.artifacts/env/community/bin/python','-IB',str(HERE/'community.py'),'--count-change-only']
    result=subprocess.run(['python3','-IB','audit/run-20261205/start_worker.py','c2','4','7','6','36','36','180','cpu',*args],
                          env={**os.environ,'BASELINE_CUTOFF':datetime.fromtimestamp(END).astimezone().isoformat()})
    receipt.write_text(json.dumps(dict(at=time.time(),uid='02631',submission_returncode=result.returncode,after=str(marker))))
    log(event='checkpointed-side-cpu-handoff',host=host,recording='02631',rc=result.returncode)
    return True

def short_changed_recordings(host):
    boundary=job/'L_R003S01C02/stages.json'
    receipt=HERE/'community-after-meeting15.json'
    unit='baseline-dec05-c2'
    if receipt.exists():
        record=json.loads(receipt.read_bytes())
        return time.time()<record['submitted']+365 and subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0
    if not boundary.is_file() or time.time()>END-365 or not boot_guard.allow(host):return False
    if subprocess.run(['systemctl','--user','is-active','--quiet','baseline-dec05-fixed-shared-objective']).returncode==0:return False
    if active():subprocess.run(['systemctl','--user','stop',UNIT],check=True)
    args=['taskset','-c','8,9','env','OMP_NUM_THREADS=2','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
          'CUDA_VISIBLE_DEVICES=','PYANNOTE_METRICS_ENABLED=0','HF_HUB_OFFLINE=1',
          '.artifacts/env/community/bin/python','-IB',str(HERE/'community.py'),'--remaining']
    moment=time.time()
    if subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode:
        result=subprocess.run(['python3','-IB','audit/run-20261205/start_worker.py','c2','4','7','6','36','36','360','cpu',*args],
                              env={**os.environ,'BASELINE_CUTOFF':datetime.fromtimestamp(END).astimezone().isoformat()})
        if result.returncode:return False
    receipt.write_text(json.dumps(dict(submitted=moment,after=str(boundary),limit_seconds=360,
        preexisting_recordings=len(list((HERE/'community').glob('*.json'))))))
    log(event='completed-meeting-yield-to-changed-clips',host=host)
    return True

prev=None
try:
    while time.time()<END-22 and not (job/'complete.json').is_file():
        h=boot_guard.host()
        if short_changed_recordings(h) or compare_count_change(h):
            time.sleep(6)
            continue
        # Give the admitted short counterfactual its slot before creating a waiting c1 unit.
        handoff=HERE/'community-count-handoff.json'
        if handoff.is_file() and time.time()-handoff.stat().st_mtime<190 and not (HERE/'community/02631.json').exists() and subprocess.run(['systemctl','--user','is-active','--quiet','baseline-dec05-c2.service']).returncode==0:
            time.sleep(6)
            continue
        if active():
            # A guard waiting alone has no model state. Release its queue position
            # when its 46 GiB admission window closes, so smaller CPU jobs can run.
            tasks=subprocess.run(['systemctl','--user','show',UNIT,'-p','TasksCurrent','--value'],
                                 capture_output=True,text=True,check=True).stdout.strip()
            waiting=tasks in ('0','1')
            if h['available']<=36*2**30 or h['full_psi10']>=.1 or (waiting and h['available']<46*2**30):
                log(event='release-unadmitted' if waiting else 'yield',host=h)
                subprocess.run(['systemctl','--user','stop',UNIT])
        elif boot_guard.allow(h) and h['available']>=46*2**30:
            log(event='admit',host=h)
            subprocess.run(['systemd-run','--user','--collect','--unit='+UNIT,'--working-directory='+str(ROOT),
                '--setenv=BASELINE_WORKER_UNIT='+UNIT.removesuffix('.service'),'-p','Type=exec','-p','KillMode=control-group',
                '-p','TimeoutStopSec=5','-p','OOMPolicy=stop','-p','Nice=12','-p','IOWeight=25','-p','MemoryHigh=15G',
                '-p','MemoryMax=18G','-p','MemorySwapMax=0','-p','RuntimeMaxSec='+str(int(END+240-time.time())-1),
                '/usr/bin/python3','-IB',str(OLD/'resources/bounded.py'),'c1','--high','15','--limit','18',
                '--stop','16.5','--start-ram','46','--floor','36','--','bash','audit/run-20261205/c1.sh'],check=True)
        elif prev is None or time.time()-prev>120:
            log(event='resource-blocked',host=h)
            prev=time.time()
        time.sleep(6)
finally:
    # At final saving the close-window service owns the already admitted job.
    if time.time()<END-25 and active():subprocess.run(['systemctl','--user','stop',UNIT])
