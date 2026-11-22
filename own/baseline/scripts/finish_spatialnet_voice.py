"""Share scarce CUDA memory with the registered full-step separation tests."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

M=Path('results/metrics')
LOG=Path('results/logs/spatialnet_voice_workflow')
OUT=M/'spatialnet_corpus_voice_choice'
SAMPLERS=M/'notsofar_matched_extractors/inference_complete.json'
SUPERVISOR=Path('results/logs/notsofar_matched_extractors_workflow/state.json')
FALLBACK=Path('/home/yereum/proj/multi-speaker/motivation_exp/.venv/bin/python')


def main():
    LOG.mkdir(exist_ok=True)
    guard=(LOG/'lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def state(tag,**fields):
        p=LOG/'state.json'
        tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(status=tag,updated_unix=time.time(),pid=os.getpid(),**fields),indent=2)+'\n');tmp.replace(p)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',HF_HUB_OFFLINE='1')
    # Reuse the verified CPU recognition environment, leaving the separator in its native interpreter.
    encoder=os.environ.get('SPEECHBRAIN_PYTHON',str(FALLBACK))
    for stage,cmd,marker in [
        ('voice',[encoder,'-u','-m','experiments.spatialnet_corpus_voice_choice'],OUT/'predictions_complete.json'),
        ('reports',[sys.executable,'-u','-m','scripts.publish_measured_results'],OUT/'all/summary.json')]:
        if marker.exists():continue
        wait=SAMPLERS if stage=='voice' else M/'spatialnet_thousand_updates_libricss/inference_complete.json'
        while not wait.exists():
            if stage=='voice' and SUPERVISOR.exists() and json.loads(SUPERVISOR.read_text()).get('status')=='failed':break
            state('waiting_for_shared_GPU' if stage=='voice' else 'waiting_for_native_test_scoring',dependency=str(wait));time.sleep(45)
        failures=0
        while not marker.exists():
            state('running',stage=stage,attempt=failures+1,command=cmd)
            before=len(list((OUT/'groups').glob('*.json')))
            with (LOG/(stage+'.log')).open('a') as f:
                rc=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
            if rc==0 and marker.exists():break
            after=len(list((OUT/'groups').glob('*.json')))
            failures=0 if after>before else failures+1
            if failures>=3:
                state('failed',stage=stage,returncode=rc,finished_groups=after)
                raise RuntimeError('Repeated failure without another completed group')
            state('retry_after_resource_failure',stage=stage,returncode=rc,finished_groups=after);time.sleep(50)
    state('completed_and_reported',summary=str(OUT/'all/summary.json'))


if __name__ == '__main__':
    from scripts.legacy_queue import start
    start()
