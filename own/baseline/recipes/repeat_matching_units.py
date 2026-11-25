"""Repeat passing public diarization conditions once in a separately installed environment."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import time

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
out=root/'outputs'
logs=root/'logs'
with (base/'evidence/results.csv').open() as f:catalog=list(csv.DictReader(f))
jobs=[]
for channel,dataset,primary in [('aishell4','AISHELL-4 test','community-aishell4-preload'),('msdwild','MSDWild few.val','community-msdwild'),
                                ('voxconverse','VoxConverse v0.3 test','community-voxconverse'),('ava','AVA-AVD test','community-ava'),('ramc','RAMC test','community-ramc')]:
    row=next(r for r in catalog if r['model']=='community' and r['dataset']==dataset)
    jobs.append(('community',channel,primary,'community-independent-'+channel,{'DER_percent':float(row['published'])}))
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
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',PYANNOTE_METRICS_ENABLED='0',TMPDIR='/dev/shm')
def launch(model,channel,primary,repeat,metrics):
    p=out/primary
    if model.startswith('diarizen'):
        score=p/'dscore.txt'
        if not score.is_file():return False
        m=re.search(r'^\*+ OVERALL \*+\s+([\d.]+)',score.read_text(),re.M)
        if not m:return False
        vals={'DER_percent':float(m[1])}
    else:
        if not (p/'score.json').is_file():return False
        vals=json.loads((p/'score.json').read_text())
    if any(abs(vals[k]-target)>(.01 if k=='speaker_count_MAE' else .1) for k,target in metrics.items()):return True
    dest=out/repeat
    if dest.exists():return True
    if model=='nemotron':
        py=root/'env/nemotron-independent/bin/python'
        command=[str(py),str(base/'recipes/nemotron.py'),channel,str(dest),'--latency',repeat.rsplit('-',1)[1],'--feature-budget','3000']
    else:
        label='community-independent' if model=='community' else 'diarizen-independent'
        py=root/'env'/label/'bin/python'
        command=[str(py),str(base/'recipes/ami.py'),model,channel,str(dest)]
        command+=['--preload'] if model=='community' else ['--diarizen-batch','4']
    print('Independent run',repeat,flush=True)
    with (logs/(repeat+'.log')).open('x') as f:
        run=subprocess.run(['flock',str(root/'large-gpu.lock'),*command],env=env,stdout=f,stderr=subprocess.STDOUT)
    if run.returncode==0 and model=='nemotron':
        with (logs/(repeat+'-score.log')).open('x') as f:
            subprocess.run([str(py),str(base/'recipes/nemo_score.py'),str(dest)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(repeat,'exit',run.returncode,flush=True)
    return True
while jobs:
    jobs=[job for job in jobs if not launch(*job)]
    if jobs:time.sleep(30)
