"""Publish completed original-data cohorts and resume the bounded LibriCSS evaluation."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from evaluation.io import digest,read_jsonl

M=Path('results/metrics')
SPATIAL=M/'spatialnet_thousand_updates_libricss'
GEOM=M/'patse_replay_geometric/full_streamed'
LOG=Path('results/logs/partial_cohorts')
RUNNER='experiments.spatialnet_partial_cohort'


def running():
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:words=p.read_bytes().split(b'\0')
        except (OSError,PermissionError):continue
        if b'-m' in words and words[words.index(b'-m')+1:][:1]==[RUNNER.encode()]:return True
    return False


def main():
    LOG.mkdir(exist_ok=True)
    guard=(LOG/'lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source=M/'patse_replay_transfer/target_scores.jsonl'
    rosters={}
    for r in read_jsonl(source):rosters.setdefault(r['overlap_bracket'],set()).add(Path(r['recording']).stem+'.json')
    if set(map(len,rosters.values()))!={48,52,76,84}:raise ValueError('Original physical recording groups differ')
    config=json.loads(Path('configs/replay_steering_choice.json').read_text())
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
    statefile=LOG/'state.json'
    state=json.loads(statefile.read_text()) if statefile.exists() else {}
    state['source_sha256']=digest(__file__)
    def store():
        state['updated_unix']=time.time();state['pid']=os.getpid()
        tmp=statefile.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(statefile)
    while True:
        avail={p.name for p in (GEOM/'recordings').glob('*.json')}
        completed=[label for label,items in rosters.items() if items.issubset(avail)]
        if len(completed)==4:completed.append('all')
        pending=any(not (M/'replay_steering_choice'/s/'summary.json').is_file() for s in completed)
        first=(SPATIAL/'groups/first_utterances/completion.json').exists();whole=(SPATIAL/'inference_complete.json').exists()
        pending |= first and not (SPATIAL/'first/summary.json').exists() or whole and not (SPATIAL/'all/summary.json').exists()
        key=sorted(completed+(['spatial_first'] if first else [])+(['spatial_whole'] if whole else []))
        if pending or key!=state.get('published'):
            with (LOG/'publish.log').open('a') as log:
                cp=subprocess.run([sys.executable,'-u','-m','scripts.publish_measured_results'],env=env,stdout=log,stderr=subprocess.STDOUT)
            state['publication_exit']=cp.returncode
            if cp.returncode==0:state['published']=key
        if not whole and not running() and time.time()-state.get('last_launch',0)>120 and state.get('attempts',0)<3:
            with Path('results/logs/spatialnet_thousand_full_cohort.log').open('a') as log:
                child=subprocess.Popen(['.venv-gpu/bin/python','-u','-m',RUNNER],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(last_launch=time.time(),attempts=state.get('attempts',0)+1,child_pid=child.pid)
        state.update(geometry_recordings=len(avail),complete_strata=completed,spatial_full=whole)
        store()
        if whole and set(config['conditions']).issubset(state.get('published',[])) and 'spatial_whole' in state['published']:return
        time.sleep(45)


if __name__ == '__main__':
    from scripts.legacy_queue import start
    start()
