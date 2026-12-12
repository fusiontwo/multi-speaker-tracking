"""Dispatch today's serial experiments and preserve a per-attempt resource record."""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

here=Path(__file__).resolve().parent
base=here.parents[1]
src=base/'audit/completion-20261203'
sys.path.insert(0,str(src/'dicow/recovery'))
import boot_guard as guard
tz=ZoneInfo('Asia/Seoul')
end=datetime(2026,12,5,11,50,tzinfo=tz).timestamp()
initial=datetime(2026,12,5,4,31,32,tzinfo=tz).timestamp()
limits={'g1':1200,'g3':2400,'g4':7200,'g5':2400,'g6':5400,'g7':max(7200,int(end-initial))}
results={'g1':here/'g1-result.json','g3':src/'variable/full-precision.json','g4':src/'gemma/counterfactual-result.json',
         'g5':src/'nemotron/chunk-result.json','g6':src/'phasecoder/replay/complete.json','g7':src/'spatex/single/matched-result.json'}

def event(name,action,**fields):
    with (here/'queue.jsonl').open('a') as f:
        print(json.dumps(dict(time=time.time(),name=name,action=action,**fields)),file=f,flush=True)

def status(name):
    r=subprocess.run(['systemctl','--user','show','baseline-dec05-'+name+'.service','-p','ActiveState','-p','Result','-p','ExecMainStatus'],text=True,capture_output=True)
    return dict(l.split('=',1) for l in r.stdout.splitlines() if '=' in l)

def launch(name,seconds):
    r=subprocess.run(['bash',str(here/'resume.sh'),name],capture_output=True,text=True,env={**__import__('os').environ,'BASELINE_SECONDS':str(max(1,int(seconds)))})
    event(name,'submit',rc=r.returncode,output=(r.stdout+r.stderr)[-700:])
    return r.returncode==0

def spent(name):
    rows=[json.loads(l) for l in (src/'resources/bounded-events.jsonl').read_text().splitlines() if l.strip()]
    own=[r for r in rows if r['name']==name and r['at']>=initial]
    starts=[r['at'] for r in own if r['event']=='start']
    total=0
    for i,t in enumerate(starts):
        stop=next((r['at'] for r in own if r['at']>=t and r['event'] in ('exit','guard-stop')),min(time.time(),starts[i+1] if i+1<len(starts) else time.time()))
        total+=stop-t
    return total,own

def main():
    from collections import deque
    pending=deque(limits)
    # Resume the rotation after the most recent real resource interruption.
    events=[json.loads(l) for l in (src/'resources/bounded-events.jsonl').read_text().splitlines()]
    recent=[r for r in events if r['at']>=initial and r['name'] in pending and r['event']=='guard-stop']
    if recent:
        last_name=recent[-1]['name']
        pending.rotate(-(list(pending).index(last_name)+1))
    last_sample=0
    while pending and time.time()<end:
        name=pending[0]
        if results[name].is_file():
            pending.popleft()
            continue
        state=guard.host()
        foreign=guard.foreign_cuda()
        already=status(name).get('ActiveState') in ('active','activating','deactivating')
        if not already and (not guard.allow(state) or foreign):
            if time.time()-last_sample>=55:
                event(name,'resource-wait',host=state,foreign=foreign)
                last_sample=time.time()
            time.sleep(2)
            continue
        elapsed,old=spent(name)
        if elapsed>=limits[name]:
            pending.popleft()
            continue
        started=time.time()
        if not already and not launch(name,limits[name]-elapsed):
            time.sleep(4)
            continue
        while time.time()<end and status(name).get('ActiveState') in ('active','activating','deactivating'):
            time.sleep(2)
        elapsed,rows=spent(name)
        current=[r for r in rows if r['at']>=started]
        last=current[-1] if current else {}
        event(name,'returned',spent=elapsed,monitor=last,state=status(name))
        pending.popleft()
        if name=='g1' and (here/'g1-work.path').exists() and (Path((here/'g1-work.path').read_text())/'native-finished').exists():
            if not results[name].exists() and time.time()<end:
                launch('g1score',max(21,limits[name]-elapsed))
        elif not results[name].exists() and elapsed<limits[name] and (not last or last.get('event')=='guard-stop' or last.get('rc')==75):
            pending.append(name)

if __name__=='__main__':main()
