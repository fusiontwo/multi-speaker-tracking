"""Serial, time-bounded dispatch using the established systemd resource guard."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
GUARD=ROOT/'audit/completion-20261203/resources'
sys.path.insert(0,str(GUARD.parent/'dicow/recovery'))
import boot_guard as guard
sys.path.insert(0,str(HERE))
from account import resource
START=datetime.fromisoformat('2026-12-06T16:15:11+09:00').timestamp()
SAVE=START+12*3600-600
END=START+12*3600
MATCH=ROOT/'.artifacts/outputs/spatex-fixed4-single-radial-20261203/matched-supervision'
SH=lambda name:['bash',str(HERE/(name+'.sh'))]
LOCK=['flock','-n','.artifacts/large-gpu.lock','flock','-n','.artifacts/dicow-second-gpu.lock']
spec={
 'spx6':(240,7,11,9.8,24,SH('fixed')), 'spgate6':(240,15,19,17,24,SH('spx_gates')), 'phase6':(210,4,6,5.7,24,SH('phase')),
 'pfix6':(210,4,6,5.7,24,SH('phase_follow')),
 'pgate6':(210,4,6,5.7,24,SH('phase_gates')),
 'prot6':(210,4,6,5.7,24,SH('phase_pairs')),
 'gemma6':(180,19,25,22,28,SH('gemma')),
 'tail6':(15,9,12,10,24,[*LOCK,'env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','NUMBA_NUM_THREADS=1','.artifacts/env/dicow-independent/bin/python','-IB',str(HERE/'dicow.py')]),
 'stft6':(20,4,8,7,24,[*LOCK,'env','TORIO_USE_FFMPEG_VERSION=5','PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','.artifacts/env/spatex-gpu/bin/python','-IB',str(HERE/'stft.py')]),
 'nemo6':(25,9,12,11.5,24,SH('nemo')),
 'dix6':(20,10,16,14,24,['env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','.artifacts/env/dixtral/bin/python','-IB','audit/completion-20261203/dixtral/replay.py','run'])}

def log(job,event,**details):
    with (HERE/'dispatch.jsonl').open('a') as out:
        print(json.dumps(dict(at=time.time(),job=job,event=event,**details)),file=out)

def unit(job):
    return 'baseline-dec05-'+job+'.service'

def active(job):
    return subprocess.run(['systemctl','--user','is-active','--quiet',unit(job)]).returncode==0

def records(job):
    rows=[json.loads(l) for l in (GUARD/'bounded-events.jsonl').read_text().splitlines()]
    return [r for r in rows if r['at']>=START and r['name']==job]

def charged(job):
    total=0
    begin=None
    for r in records(job):
        if r['event']=='start':
            begin=r['at']
        elif r['event'] in ('guard-stop','exit') and begin is not None:
            total+=r['at']-begin
            begin=None
    return total

def eligible_dix():
    p=subprocess.run(['findmnt','-rn','-S','/dev/nvme0n1p4','-o','FSTYPE,OPTIONS'],text=True,capture_output=True)
    return any('ro' in line.split()[-1].split(',') and line.split()[0] in ('ntfs','fuseblk','ntfs3') for line in p.stdout.splitlines())

def submitted(job,sec,cmd=None):
    _,hi,mx,stop,floor,command=spec[job]
    args=['python3','-IB','audit/run-20261205/start_worker.py',job,*map(str,(hi,mx,stop,42 if job=='spgate6' else 36,floor,sec)),'gpu',*(cmd or command)]
    log(job,'submitted',seconds=sec,cmd=args)
    subprocess.run(args,env={**os.environ,'BASELINE_CUTOFF':datetime.fromtimestamp(SAVE).astimezone().isoformat()},check=True)

def settle(job):
    start=time.time()
    while active(job) and time.time()<SAVE:
        # Admission is shared. A failed candidate does not own the GPU slot.
        if time.time()-start>45 and not any(r['event']=='start' and r['at']>start-60 for r in records(job)):
            if not subprocess.run(['systemctl','--user','show',unit(job),'-p','TasksCurrent','--value'],capture_output=True,text=True).stdout.strip() in ('0','1'):
                time.sleep(5);continue
            log(job,'admission-blocked',host=guard.host(),foreign=guard.foreign_cuda())
            subprocess.run(['systemctl','--user','stop',unit(job)])
            break
        time.sleep(5)
    if time.time()>=SAVE and active(job):
        subprocess.run(['systemctl','--user','stop',unit(job)])

def complete(job):
    if job=='gemma6' and (HERE/'gemma/window-finished.json').exists():return True
    if job=='phase6':return all((HERE/'phase'/r).is_file() for r in ('complete.json','6m-control.json'))
    if job=='prot6':
        gates=HERE/'phase/registered-gate4'
        if any(json.loads(p.read_bytes())['passed'] for p in gates.glob('*/decision.json')):return True
        return all((HERE/'phase/batch512-optimizer'/arm/'endpoint.json').is_file() for arm in ('moments_zero','paper_lr')) and (HERE/'phase/array-frame/physical-development.json').is_file() and (HERE/'phase/array-frame/rooms.json').is_file() and (HERE/'phase/array-frame/endpoint.json').is_file() and (HERE/'phase/source-support.json').is_file() and (HERE/'phase/transition-batch512/endpoint.json').is_file() and (HERE/'phase/eight-training/split_pairs/development.json').is_file() and (HERE/'phase/channel-positions/public6m.json').is_file() and (HERE/'phase/channel-count/public6m.json').is_file() and (gates/'repeat-acoustic-routed/decision.json').is_file() and (HERE/'phase/rotation-pairs/done.json').is_file() and all((HERE/'phase/transition-controls'/arm/'comparison.json').is_file() for arm in ('slower-step','delay-elevation','azimuth-trunk','ramp-elevation-joint','ramp-elevation-routed','ramp-distance-joint','ramp-distance-routed'))
    if job=='nemo6':
        first=HERE/'nemo/intervention/first/outcome.json'
        return (HERE/'nemo/linear/comparison.json').is_file() and first.is_file() and (json.loads(first.read_bytes())['compared_to_archived_first_posterior']['B']['matching_recordings']==16 or (HERE/'nemo/intervention/all/outcome.json').is_file())
    if job=='pgate6':
        g=HERE/'phase/registered-gate4'
        if not all((g/a/'decision.json').is_file() for a in ('tile','repeat')):return False
        return (g/'repeat-recovered/decision.json').is_file() or any(json.loads((g/a/'decision.json').read_bytes())['passed'] for a in ('tile','repeat'))
    paths={'pgate6':'phase/registered-gate4/repeat/decision.json','prot6':'phase/rotation-pairs/done.json','pfix6':'phase/geometry-curriculum/done.json','spgate6':'spx-gates-finished.json','phase6':'phase/complete.json','tail6':'dicow/comparison.json','gemma6':'gemma/dev-11000.json','nemo6':'nemo/comparison.json'}
    if job in paths:return (HERE/paths[job]).is_file()
    if job=='dix6':return (GUARD.parent/'dixtral/result.json').exists()
    if job=='stft6':return (HERE/'stft-edges.json').is_file() and (HERE/'stft-fft.json').is_file() and (HERE/'stft-inverse.json').is_file() and (HERE/'stft-downstream.json').is_file() and len(list((HERE/'stft').glob('*.json')))==3
    return (HERE/'spx-done.json').exists()

def main():
    with (HERE/'dispatch.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main_locked()

def main_locked():
    failed=set()
    mount_waiting=False
    queue=['spx6','spgate6','phase6','pfix6','gemma6','pgate6','spx6','spgate6','prot6','tail6','stft6','nemo6','dix6']
    if (HERE/'spx-first-levels.json').exists():
        queue=['phase6','pfix6','gemma6','pgate6','spx6','spgate6','prot6','tail6','stft6','nemo6','dix6']
    if (HERE/'phase/transition-controls/delay-elevation/comparison.json').exists():
        queue=[job for job in queue if job!='prot6']+['prot6']
    for job in queue:
        if not active(job):
            continue
        log(job,'adopted')
        settle(job)
        events=records(job)
        if events and events[-1]['event']=='start':
            path=HERE/'used.json'
            used=json.loads(path.read_bytes()) if path.exists() else {}
            used[job]=max(used.get(job,0),charged(job))+time.time()-events[-1]['at']
            path.write_text(json.dumps(used))
    while time.time()<SAVE-22:
        if mount_waiting and eligible_dix():
            failed.discard('dix6')
            mount_waiting=False
        pending=False
        resource_blocked=False
        for job in queue:
            if time.time()>=SAVE-22:break
            if complete(job) or job in failed:continue
            if job=='pgate6' and not (HERE/'phase/geometry-curriculum/channel_order.json').exists():continue
            if job=='prot6' and not (HERE/'phase/geometry-curriculum/done.json').exists():continue
            if job=='pfix6' and not ((HERE/'phase/complete.json').is_file() and json.loads((HERE/'phase/carry/cursor.json').read_bytes()).get('first_constant')):continue
            if job=='spgate6' and not ((HERE/'spx-done.json').exists() and json.loads((HERE/'spx-done.json').read_bytes()).get('eligible_for_native')):continue
            if job=='dix6' and not eligible_dix():
                log(job,'ntfs-unmounted-or-not-ro')
                mount_waiting=True
                failed.add(job)
                continue
            budget=int(min(spec[job][0]*60-charged(job),SAVE-time.time()-2))
            # systemd may stop a service before the guard can write a final receipt.
            # Count those measured intervals using monotonic dispatcher timestamps.
            if (HERE/'used.json').exists():
                own=json.loads((HERE/'used.json').read_text())
                budget=int(min(budget,spec[job][0]*60-own.get(job,0)))
            if job=='spgate6':
                used=json.loads((HERE/'used.json').read_bytes()) if (HERE/'used.json').exists() else {}
                budget=min(budget,int(14400-sum(max(charged(n),used.get(n,0)) for n in ('spx6','spgate6'))))
            if job in ('pfix6','pgate6','prot6'):
                used=json.loads((HERE/'used.json').read_bytes()) if (HERE/'used.json').exists() else {}
                budget=min(budget,int(12600-sum(max(charged(n),used.get(n,0)) for n in ('phase6','pfix6','pgate6','prot6'))))
            if budget<22:continue
            pending=True
            h=guard.host()
            other=guard.foreign_cuda()
            if not guard.allow(h) or other:
                log(job,'resource-blocked',host=h,foreign=other)
                resource_blocked=True
                continue
            # Enforce the shared model limit across dispatcher restarts and services
            # terminated by systemd before their child could send a final receipt.
            measured=resource()
            family=next((names for names in (('spx6','spgate6'),('phase6','pfix6','pgate6','prot6'))
                         if job in names),(job,))
            budget=min(budget,int(spec[job][0]*60-sum(measured[k]['child_wall_seconds'] for k in family)))
            if budget<22:continue
            tick=time.time()
            cmd=SH('spx_next') if job=='spx6' else None
            submitted(job,budget,cmd)
            settle(job)
            events=[r for r in records(job) if r['at']>=tick]
            began=next((r['at'] for r in events if r['event']=='start'),None)
            end=next((r for r in reversed(events) if r['event']!='start'),{})
            used_path=HERE/'used.json'
            used=json.loads(used_path.read_text()) if used_path.exists() else {}
            if began is not None:
                used[job]=max(used.get(job,0)+(end.get('at',time.time())-began),charged(job))
                temp=used_path.with_suffix('.tmp')
                temp.write_text(json.dumps(used));temp.replace(used_path)
            log(job,'returned',events=events)
            if end.get('event')=='exit' and end['rc'] not in (0,75):
                failed.add(job)
        if not pending:
            if mount_waiting and not complete('dix6'):
                # Observe the mount only. A newly available read-only volume can
                # admit the original target before the save interval starts.
                started=time.time()
                time.sleep(min(45,max(0,SAVE-22-started)))
                log('dix6','passive-asset-wait',begin=started)
                continue
            break
        if resource_blocked:
            for _ in range(15):
                time.sleep(1)
                if guard.allow(guard.host()) and not guard.foreign_cuda():break
        else:
            time.sleep(15)
    log('gpu','dispatcher-return')

if __name__=='__main__':main()
