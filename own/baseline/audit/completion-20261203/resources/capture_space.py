"""Preserve in-flight baseline work if other writers approach the producer's capture reserve."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
FLOOR=31_000_000_000+11_000_000_000
# Cover about five polling intervals at the observed external write rate; a thaw
# leaves space for one 275 MiB optimizer commit and one decoder scratch allocation.
PAUSE=FLOOR+512*2**20
RESUME=FLOOR+1024*2**20
UNITS=('dicow-direct-20261203','diarizen-v2-aishell4-full-cpu','spatex-ditd-fullscene-cpu',
       'spatex-cpu-checkpointed-controls-1203','spatex-fixed4-equal-energy-1203',
       'phasecoder-real-g3-counters-1203','spatex-fixed4-enrolled-activity-gate3',
       'spatex-fixed4-full-pair-training','spatex-native-standard-heldout-1203',
       'phasecoder-bound-collapse-replay-1203','dixtral-original-plaza-raw-1203',
       'nemotron-native-first-chunk-1203','spatex-variable-fp32-b-1203',
       'spatex-native-batch-precision-1203','phasecoder-held-g3-after-fixed4-1203',
       'spatex-fixed4-single-radial-1203','phasecoder-gemma-t2-learning-1203',
       'spatex-fixed4-single-arm-completion-1203','spatex-variable-finish-ten-1203',
       'phasecoder-gemma-t2-paper-gain-1203','spatex-fixed4-offline-validate-1203',
       'dicow-nsf-b-token-recovery-1203','dicow-nsf-b-token-audit-1203')
STATE=HERE/'paused-by-capture-guard.json'


def state(unit):
    p=subprocess.run(['systemctl','--user','show',unit,'-p','ActiveState','-p','FreezerState','-p','InvocationID'],
                     capture_output=True,text=True)
    return dict(s.split('=',1) for s in p.stdout.splitlines() if '=' in s)


def save(held):
    tmp=STATE.with_suffix('.pending')
    tmp.write_text(json.dumps(held,indent=2)+'\n')
    tmp.replace(STATE)


def event(what,unit,free,key):
    with (HERE/'events.jsonl').open('a') as f:
        f.write(json.dumps(dict(at=time.time(),action=what,unit=unit,free_bytes=free,invocation=key))+'\n')


def run():
    held=json.loads(STATE.read_bytes()) if STATE.is_file() else {}
    next_check=time.monotonic()+300
    while True:
        free=shutil.disk_usage(ROOT).free
        if free<PAUSE:
            for unit in UNITS:
                v=state(unit)
                if unit in held or v.get('ActiveState')!='active' or v.get('FreezerState')!='running':
                    continue
                if subprocess.run(['systemctl','--user','freeze',unit]).returncode==0:
                    held[unit]=v['InvocationID']
                    save(held)
                    event('freeze',unit,free,v['InvocationID'])
        elif free>=RESUME and held:
            for unit,key in list(held.items()):
                v=state(unit)
                if v.get('InvocationID')==key and v.get('FreezerState')=='frozen':
                    if subprocess.run(['systemctl','--user','thaw',unit]).returncode:
                        continue
                    event('thaw',unit,free,key)
                del held[unit]
                save(held)
        if time.monotonic()>=next_check and not held:
            if not any(state(unit).get('ActiveState') in ('active','activating') for unit in UNITS):
                return
            next_check=time.monotonic()+300
        time.sleep(3)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['show','watch'])
    if p.parse_args().action=='show':
        print(json.dumps(dict(free_bytes=shutil.disk_usage(ROOT).free,capture_bytes=31_000_000_000,
                              additional_bytes=11_000_000_000,pause_bytes=PAUSE,resume_bytes=RESUME,
                              held=json.loads(STATE.read_bytes()) if STATE.is_file() else {})))
    else:
        run()
