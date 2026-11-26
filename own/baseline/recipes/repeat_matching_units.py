"""Repeat passing public diarization conditions once in a separately installed environment."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'tools'))
from diarization_score_files import diarizen_score_file
root=(base/'.artifacts').resolve()
out=root/'outputs'
logs=root/'logs'
with (base/'evidence/results.csv').open() as f:catalog=list(csv.DictReader(f))
jobs=[]
for model,overlap in [('diarizen','2'),('diarizen-v2','4')]:
    for channel,dataset in [('sdm','AMI SDM'),('alimeeting','AliMeeting test'),('aishell4','AISHELL-4 test'),('nsf','NOTSOFAR-1 SC'),
                            ('msdwild','MSDWild few.val'),('voxconverse','VoxConverse v0.3 test'),('ramc','RAMC test')]:
        if model=='diarizen' and channel in ('sdm','alimeeting'):continue
        row=next(r for r in catalog if r['model']=='diarizen' and r['dataset']==dataset and overlap+'-speaker' in r['condition'])
        folder=model+'-'+('aishell4-sox' if channel=='aishell4' else channel)
        jobs.append((model,channel,folder,model+'-independent-'+channel,{'DER_percent':float(row['published'])}))
for channel,dataset in [('nsf-sc','NOTSOFAR1 SC'),('nsf-mhm','NOTSOFAR1 MHM'),('ali-far','AliMeeting Test Far'),('sdm','AMI Test SDM'),('ihm','AMI Test MHM')]:
    for latency in ('30.4','1.04','0.64','0.32'):
        if (channel,latency) in [('nsf-mhm','30.4'),('ali-far','30.4')]:continue
        if channel in ('sdm','ihm') and latency!='0.64':continue
        if channel=='nsf-sc' and latency=='30.4':continue
        scores={r['metric']:float(r['published']) for r in catalog if r['model']=='nemotron' and r['dataset']==dataset and r['condition']==latency+' s'}
        assert scores
        jobs.append(('nemotron',channel,'nemo-'+channel+'-'+latency,'nemo-independent-'+channel+'-'+latency,scores))
parser = argparse.ArgumentParser()
parser.add_argument('--only', nargs='+', choices=[job[3] for job in jobs], help='monitor only these independent runs')
parser.add_argument('--gpu-lock',type=Path,default=root/'large-gpu.lock',help='GPU lease used for the selected independent runs')
args = parser.parse_args()
if args.only:
    jobs = [job for job in jobs if job[3] in args.only]
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',PYANNOTE_METRICS_ENABLED='0',
         DIARIZEN_SKIP_BUSY='1',TMPDIR='/dev/shm')
def measured(model, channel, p):
    if model.startswith('diarizen'):
        score=diarizen_score_file(p,channel,base)
        if score is None:return None
        m=re.search(r'^\*+ OVERALL \*+\s+([\d.]+)',score.read_text(),re.M)
        return {'DER_percent':float(m[1])} if m else None
    score=p/'score.json'
    return json.loads(score.read_text()) if score and score.is_file() else None


def launch(model,channel,primary,repeat,metrics):
    vals=measured(model,channel,out/primary)
    if vals is None:return False
    if any(abs(vals[k]-target)>(.01 if k=='speaker_count_MAE' else .1) for k,target in metrics.items()):return True
    dest=out/repeat
    if measured(model,channel,dest) is not None:return True
    run_lock = dest/'.run.lock'
    if model.startswith('diarizen') and run_lock.is_file():
        with run_lock.open('a') as guard:
            try:
                fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return False
    if model=='nemotron':
        py=root/'env/nemotron-independent/bin/python'
        command=[str(py),str(base/'recipes/nemotron.py'),channel,str(dest),'--latency',repeat.rsplit('-',1)[1],'--feature-budget','3000']
    else:
        py=root/'env/diarizen-independent/bin/python'
        command=[str(py),str(base/'recipes/ami.py'),model,channel,str(dest)]
        command+=['--diarizen-batch','4']
    print('Independent run',repeat,flush=True)
    with args.gpu_lock.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if measured(model,channel,dest) is not None:return True
        decode=True
        if dest.exists():
            if model=='nemotron':
                rows=[json.loads(line) for line in (dest/'audio.jsonl').read_text().splitlines()]
                expected={Path(row['audio_filepath']).stem for row in rows}
                present={p.stem for p in (dest/'rttm').glob('*.rttm')}
                count=160 if channel.startswith('nsf-') else 20 if channel.startswith('ali-') else 16
                if len(rows)!=len(expected) or len(expected)!=count or present!=expected:
                    raise RuntimeError(f'Incomplete NeMo decode in {dest}: {len(present)}/{len(expected)} RTTMs')
                decode=False
            else:
                command+=['--resume']
        if decode:
            with (logs/(repeat+'.log')).open('a') as f:
                finished = subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT)
                if model.startswith('diarizen') and finished.returncode == os.EX_TEMPFAIL:
                    return False
                finished.check_returncode()
        if model=='nemotron':
            with (logs/(repeat+'-score.log')).open('a') as f:
                subprocess.run([str(py),str(base/'recipes/nemo_score.py'),str(dest)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    assert measured(model,channel,dest) is not None
    print(repeat,'complete',flush=True)
    return True
while jobs:
    jobs=[job for job in jobs if not launch(*job)]
    if jobs:time.sleep(30)
