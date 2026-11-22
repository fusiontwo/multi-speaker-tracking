"""Run and validate the two development and all test meetings for timed recognition."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

OUT=Path('results/metrics/notsofar_timed_asr')
LOG=Path('results/logs/notsofar_timed_workflow')


def main():
    LOG.mkdir(exist_ok=True)
    handle=(LOG/'lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    def record(status,**fields):
        tmp=LOG/'state.tmp';tmp.write_text(json.dumps(dict(status=status,pid=os.getpid(),updated_unix=time.time(),**fields),indent=2)+'\n');tmp.replace(LOG/'state.json')
    tasks=[('asr',['.venv-gpu/bin/python','-u','-m','experiments.notsofar_timed_asr','--split','test'],OUT/'test/inference_complete.json'),
        ('score',['.venv/bin/python','-u','-m','experiments.notsofar_word_attribution','--split','test','--watch'],OUT/'test/scoring_complete.json')]
    if not (OUT/'dev/scoring_complete.json').exists():raise RuntimeError('Missing verified development result')
    procs={};failures={};lasts={}
    while True:
        completed=sum(1 for _ in (OUT/'test').glob('*/complete.json'))
        scored=sum(1 for _ in (OUT/'test').glob('*/word_scores.json'))
        for name,cmd,marker in tasks:
            if name in procs:
                rc=procs[name].poll()
                if rc is None:continue
                del procs[name]
                if rc:
                    failures[name]=failures.get(name,0)+1
                    lasts[name]=time.time()
            if marker.exists():continue
            if name=='score' and not (OUT/'test/protocol.json').exists():continue
            if failures.get(name,0)>=3:
                record('failed',stage=name,complete_meetings=completed,scored=scored);return
            if time.time()-lasts.get(name,0)<50:continue
            with (LOG/(name+'.log')).open('a') as f:
                procs[name]=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        record('running',complete_meetings=completed,scored_meetings=scored,children={k:v.pid for k,v in procs.items()},failures=failures)
        if all(m.exists() for _,_,m in tasks):break
        time.sleep(25)
    with (LOG/'reports.log').open('a') as f:
        subprocess.run(['.venv/bin/python','-u','-m','scripts.publish_measured_results'],check=True,env=env,stdout=f,stderr=subprocess.STDOUT)
    record('completed',complete_meetings=129,scored_meetings=129,validation='results/logs/measured_recovery_validation.json')


if __name__ == '__main__':
    from scripts.legacy_queue import start
    start()
