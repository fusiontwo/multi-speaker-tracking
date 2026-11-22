"""Run matched full-step samplers as soon as the geometric ASR worker releases the GPU."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

OUT=Path('results/metrics/notsofar_matched_extractors')
LOG=Path('results/logs/notsofar_matched_extractors_workflow')
GEOMETRY=Path('results/metrics/patse_replay_geometric/full_streamed/inference_complete.json')


def main():
    LOG.mkdir(exist_ok=True)
    guard=(LOG/'lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    def state(status,**kwargs):
        tmp=LOG/'state.tmp'
        tmp.write_text(json.dumps(dict(status=status,updated_unix=time.time(),pid=os.getpid(),**kwargs),indent=2)+'\n')
        tmp.replace(LOG/'state.json')
    while not GEOMETRY.exists():
        state('waiting_for_Whisper_worker_GPU_release',dependency=str(GEOMETRY));time.sleep(45)
    for tag,interpreter,task,marker in [
            ('inference','.venv-gpu/bin/python','experiments.notsofar_matched_extractors',OUT/'inference_complete.json'),
            ('analysis','.venv/bin/python','experiments.notsofar_extractor_analysis',OUT/'summary.json'),
            ('reports','.venv/bin/python','scripts.publish_measured_results',LOG/'published.json')]:
        if marker.exists():continue
        cmd=[interpreter,'-u','-m',task]
        for attempt in range(3):
            state('running',stage=tag,command=cmd,attempt=attempt+1)
            with (LOG/(tag+'.log')).open('a') as f:code=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env).returncode
            if code==0:break
            state('retry_pending',stage=tag,returncode=code,attempt=attempt+1)
            time.sleep(45)
        if code:state('failed',stage=tag,returncode=code);raise RuntimeError(task)
        if tag=='reports':marker.write_text(json.dumps(dict(time_unix=time.time(),command=cmd))+'\n')
        if not marker.exists():raise ValueError('Missing completion evidence for '+tag)
    state('completed',cohort=str(OUT/'summary.json'))


if __name__ == '__main__':
    from scripts.legacy_queue import start
    start()
