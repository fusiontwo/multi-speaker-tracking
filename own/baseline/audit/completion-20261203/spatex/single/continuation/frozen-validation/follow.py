"""Re-score matched, immutable endpoints once after the timed optimization worker is done."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import complete_arms as original

def read(path):
    return json.loads(path.read_bytes())

def write(path,doc):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(doc,indent=2)+'\n');tmp.replace(path)

def score(arm,step):
    history=HERE/(arm+'-leases.json')
    leases=read(history) if history.exists() else []
    # A supervisor interrupt is charged conservatively up to its own max.
    if leases and 'spent' not in leases[-1]:
        record=leases[-1]
        record['spent']=min(record['reserved'],max(0,time.time()-record['start']))
        record['outcome']='supervisor interrupted'
        write(history,leases)
    while not (HERE/(arm+'.json')).exists():
        left=int(6300-sum(v['spent'] for v in leases))
        if left<=0:
            return
        with (original.AUDIT/'large-cpu-training.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            while original.available()<23*2**30 or shutil.disk_usage(original.ROOT).free<43_200_000_000:
                time.sleep(15)
            start=time.time()
            v=dict(start=start,reserved=left,invocation=os.environ.get('INVOCATION_ID'))
            leases.append(v);write(history,leases)
            log=HERE/f'{arm}-{len(leases)}.log'
            with log.open('a') as out:
                answer=subprocess.run(['timeout','--kill-after=10',str(left),'taskset','-c','6,7',
                                       '/usr/bin/python3','-B',str(original.AUDIT/'spatex/host_guard.py'),
                                       str(original.PYTHON),'-IB',str(HERE/'score.py'),arm,str(step)],
                                      stdout=out,stderr=subprocess.STDOUT)
            end=time.time()
            output=log.read_text(errors='replace')
            pressure=original.PRESSURE in output or 'Host needs 23 GiB' in output
            v.update(spent=min(left,original.active_runtime(start,end,v['invocation'],'spatex-fixed4-offline-validate-1203')),exit=answer.returncode,
                     outcome='pressure' if pressure else ('scored' if answer.returncode==0 else 'stopped'))
            write(history,leases)
        if answer.returncode and not pressure:
            return
        if pressure:
            time.sleep(30)

def main():
    unit='spatex-fixed4-single-arm-completion-1203'
    while subprocess.run(['systemctl','--user','is-active','--quiet',unit]).returncode==0:
        time.sleep(25)
    if (HERE.parent/'result.json').exists():
        result=read(HERE.parent/'result.json')
        assert result['updates_per_arm']==8
        write(HERE/'result.json',dict(mode='original evaluation completed',source=str(HERE.parent/'result.json'),
                                      presentations=result['matched_presentations'],criteria=result['criteria']))
        return
    arms=('original','radial')
    saved={a:len(read(original.OUT/a/'progress.json')) if (original.OUT/a/'progress.json').exists() else 0 for a in arms}
    if all(saved[a]==8 for a in arms):
        step=758
    elif all((HERE.parent/'retained'/(a+'.json')).is_file() for a in arms):
        step=757
    else:
        write(HERE/'partial.json',dict(reason='No 64- or 56-presentation matched pair available',native_updates=saved))
        return
    positive=read(HERE.parent/'independent-endpoints.json')['release85']
    assert positive['fresh']['counts']['joint']>=12 and positive['fresh']['counts']['quiet']>=12
    for a in arms:
        score(a,step)
    if not all((HERE/(a+'.json')).is_file() for a in arms):
        write(HERE/'partial.json',dict(reason='Read-only evaluation interrupted or inference allowance exhausted',
                                       native_updates=saved,attempted_step=step))
        return
    endpoints={a:read(HERE/(a+'.json')) for a in arms}
    assert endpoints['original']['parent_sha256']==endpoints['radial']['parent_sha256']
    assert endpoints['original']['rosters']==endpoints['radial']['rosters']
    assert all(v['global_step']==step and v['presentations']==(step-750)*8 for v in endpoints.values())
    tally={a:{split:item['counts'] for split,item in doc['independent'].items()} for a,doc in endpoints.items()}
    h=tally['radial']['historical'];f=tally['radial']['fresh']
    checks=dict(historical=h['normal']>=12 and h['switched']>=12,fresh=f['quiet']>=12 and f['joint']>=12,
                additional_quiet_selections=f['quiet']-tally['original']['fresh']['quiet']>=2)
    write(HERE/'result.json',dict(mode='offline equal-exposure scoring',native_updates=saved,global_step=step,
          full_exposure=step==758,training_presentations=(step-750)*8,counts=tally,criteria=checks,
          hashes={a:hashlib.sha256((HERE/(a+'.json')).read_bytes()).hexdigest() for a in arms},official_gate_change=False))

if __name__=='__main__':
    main()
