"""Allocate the December 5 follow-up lease using committed results and measured worker runtimes."""
import json
import os
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parents[1]
source=root/'audit/completion-20261203'
worker=here/'worker.sh'
cutoff=datetime.fromisoformat(os.environ['BASELINE_CUTOFF']).timestamp()
start=datetime.fromisoformat('2026-12-05T13:02:26+09:00').timestamp()
sys.path.insert(0,str(source/'dicow/recovery'))
import boot_guard as guard
units={'tail':'tail','gemma':'g4','fixed':'g7','phase':'g6','precision':'precision','nemotron':'g5','dixtral':'dixtral'}
caps={'tail':1200,'gemma':14400,'fixed':36000,'phase':21600,'precision':2400,'nemotron':2400,'dixtral':1200}
targets={'tail':source/'dicow/tail/results.json','gemma':here/'gemma-train-pairs/result.json',
         'fixed':source/'spatex/single/matched-result.json','phase':here/'phase-transfer/complete.json',
         'precision':here/'batch-eight-result.json','nemotron':source/'nemotron/chunk-result.json',
         'dixtral':source/'dixtral/result.json'}

def log(job,event,**data):
    with (here/'queue.jsonl').open('a') as f:
        print(json.dumps(dict(at=time.time(),job=job,event=event,**data)),file=f,flush=True)

def active(key):
    return subprocess.run(['systemctl','--user','is-active','--quiet','baseline-dec05-'+key+'.service']).returncode==0

def launch(job, seconds):
    return subprocess.run(['bash',str(worker),job],env={**os.environ,'BASELINE_SECONDS':str(max(21,int(seconds)))}).returncode==0

def current_events(key,since):
    with (source/'resources/bounded-events.jsonl').open() as f:
        return [r for line in f if (r:=json.loads(line))['at']>=since and r['name']==key]

def run_gpu():
    # Commit early updates in each of the three fixed-4 arms before reserving the first independent PhaseCoder run.
    items=deque([('tail',1200),('gemma',14400),('fixed',1800),('phase',7200),('fixed',12600),
                 ('precision',2400),('nemotron',2400),('dixtral',1200)])
    ledger={k:0. for k in units}
    failed=set()
    # Reuse the tail service already submitted during initial resource admission.
    initial_tail=True
    previous=[row for line in (here/'queue.jsonl').read_text().splitlines() if (row:=json.loads(line)).get('event')=='returned']
    if previous:
        ledger.update(previous[-1]['cumulative'])
        items=deque([('gemma',14400),('fixed',1800),('phase',7200),('fixed',12600),
                     ('tail',1200),('precision',2400),('nemotron',2400),('dixtral',1200)])
        initial_tail=False
        if time.time()-start>7*3600:
            # Each core path has now had a real allocation. Gemma needs its first
            # post-29 update; retain an admission for each outstanding native evaluation.
            items=deque([('gemma',7200),('phase',5400),('fixed',10800),
                         ('tail',1200),('precision',2400),('nemotron',2400),('dixtral',1200)])
    adopt_since={}
    if time.time()-start>9*3600:
        # In the remaining stable window, finish Gemma before the long matched
        # trainer. One hour covers 128 updates in each arm at its measured rate.
        items=deque([('gemma',5400),('fixed',3600),('tail',1200),('precision',2400),
                     ('nemotron',2400),('dixtral',1200),('phase',3600),('fixed',7200)])
        for row in reversed([json.loads(l) for l in (here/'queue.jsonl').read_text().splitlines()]):
            if row.get('event')=='submitted' and active(units[row['job']]):
                job=row['job']
                if job not in adopt_since:
                    adopt_since[job]=row['at']-1
                    items.appendleft((job,row['budget_seconds']))
                    break
    while items and time.time()<cutoff-24:
        job,slice_seconds=items.popleft()
        key=units[job]
        if (targets[job].is_file() and job not in adopt_since) or job in failed:continue
        if job=='dixtral' and subprocess.run(['findmnt','-S','/dev/nvme0n1p4'],stdout=subprocess.DEVNULL).returncode:
            log(job,'NTFS unmounted');continue
        take=min(slice_seconds,caps[job]-ledger[job],cutoff-time.time()-2)
        if take<21:continue
        adopted=job in adopt_since or (initial_tail and job=='tail' and active(key))
        initial_tail=False
        if not adopted:
            # A shared occupancy block prevents every GPU entry. An idle window belongs to the next scheduled model.
            next_sample=0
            while time.time()<cutoff-24:
                state=guard.host(); foreign=guard.foreign_cuda()
                if not foreign and guard.allow(state):break
                if time.time()>next_sample:
                    log(job,'admission-wait',host=state,foreign=foreign)
                    next_sample=time.time()+300
                time.sleep(3)
            if time.time()>=cutoff-24:break
        since=adopt_since.pop(job,start) if adopted else time.time()
        if not adopted and not launch(job,take):log(job,'submission-failed');failed.add(job);continue
        log(job,'adopted' if adopted else 'submitted',unit=key,budget_seconds=int(take))
        while active(key) and time.time()<cutoff:time.sleep(2)
        events=current_events(key,since)
        began=next((r['at'] for r in events if r['event']=='start'),None)
        end=next((r for r in reversed(events) if r['event'] in ('exit','guard-stop')),{})
        elapsed=(end.get('at',time.time())-began) if began else 0
        ledger[job]+=elapsed
        log(job,'returned',active_seconds=elapsed,cumulative=ledger,terminal=end)
        if targets[job].exists():continue
        if end.get('event')=='exit' and end.get('rc') not in (0,75):
            failed.add(job);continue
        remaining=caps[job]-ledger[job]
        if remaining<22:continue
        if (job=='gemma' and (here/'phase-curriculum/complete.json').exists()
                and end.get('event')=='guard-stop'
                and time.time()<datetime.fromisoformat('2026-12-05T23:40:00+09:00').timestamp()):
            # All GPU entries are blocked by the same foreign client. The two other
            # core models have trained; give the first usable span to the 29-update adapter.
            items.appendleft((job,min(remaining,5400)))
            continue
        if job in ('fixed','phase','gemma'):
            # Once all initial training slots have had a chance, assign unused time to unfinished training.
            if not any(name==job for name,_ in items):
                if time.time()-start<=7*3600 and (not began or end.get('event')=='guard-stop'):
                    items.insert(min(2,len(items)),(job,min(remaining,3600)))
                else:items.append((job,min(remaining,3600)))
        elif not began or end.get('event')=='guard-stop':
            items.append((job,min(remaining,slice_seconds)))
    log('gpu','dispatcher-finished',cumulative=ledger)

def run_cpu():
    community=source/'community/august-full.json'
    diarizen=root/'audit/diarizen-v2-followup/full-meeting/complete.json'
    for name,receipt,limit in [('c2',community,28800),('c2score',source/'community/august-score.json',1800),('c1',diarizen,28800)]:
        if name=='c2score' and not community.exists():continue
        since=start
        while time.time()<cutoff-24 and not receipt.is_file():
            if not active(name):
                state=subprocess.run(['systemctl','--user','show','baseline-dec05-'+name,'-p','SubState','--value'],capture_output=True,text=True)
                if state.stdout.strip()!='auto-restart':
                    events=current_events(name,since)
                    if events and events[-1].get('event')=='exit' and events[-1].get('rc') not in (0,75):
                        log(name,'worker-error',terminal=events[-1])
                        break
                    since=time.time()
                    log(name,'resume');launch(name,limit)
            time.sleep(10)

if __name__=='__main__':
    if sys.argv[1]=='cpu':run_cpu()
    else:run_gpu()
