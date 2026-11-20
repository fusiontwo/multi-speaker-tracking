"""Small genuine end-to-end development runs, isolated from benchmark results."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from .common import dump,progress

def run(args):
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    jobs=[
        ('diar_experiment',['--device-policy','one_mc_per_meeting','--limit','1','--seconds','30','--output',str(out/'diar')]),
        ('tse_experiment',['--repeats','1','--smoke','--output',str(out/'tse')]),
        ('language_experiment',['--diarization',str(out/'diar'),'--limit','1','--targets','2','--output',str(out/'text')]),
        ('audio_language_experiment',['--diarization',str(out/'diar'),'--sessions','1','--windows','1','--output',str(out/'audio')]),
        ('fusion_experiment',['--audio-cases',str(out/'audio'),'--output',str(out/'fusion')])]
    checks=[]
    for module,argv in jobs:
        command=[sys.executable,'-u','-m','aslbench.'+module,*argv];t=time.perf_counter()
        with (out/(module+'.log')).open('w') as log:
            r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
        checks.append(dict(module=module,command=command,exit_code=r.returncode,seconds=time.perf_counter()-t))
        dump(out/'checks.json',checks);progress('pipeline_preflight',module=module,exit_code=r.returncode)
        if r.returncode:raise RuntimeError(f'Preflight failed: {module}; see {out}')
    tse=[json.loads(l) for l in (out/'tse/trials.jsonl').read_text().splitlines()]
    if len(tse)!=8 or {r['target_present'] for r in tse}!={True,False}:raise RuntimeError('Incomplete TSE positive/negative smoke')
    fusion=json.loads((out/'fusion/summary.json').read_text())
    if fusion['n_cases']!=1 or not fusion['all_eight_conditions']:raise RuntimeError('Incomplete fusion smoke')
    dump(out/'completion.json',dict(status='passed',scope='One development sample, not benchmark evidence',checks=checks))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);run(p.parse_args())
