"""Repeat complete public diarization conditions once in a separately installed environment."""
import argparse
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
jobs=[]
for model in ('diarizen','diarizen-v2'):
    for channel in ('sdm','alimeeting','aishell4','nsf','msdwild','voxconverse','ramc'):
        if model=='diarizen' and channel in ('sdm','alimeeting'):continue
        folder=model+'-'+('aishell4-sox' if channel=='aishell4' else channel)
        jobs.append((model,channel,folder,model+'-independent-'+channel))
for channel in ('nsf-sc','nsf-mhm','ali-far','ali-near','sdm','ihm'):
    for latency in ('30.4','1.04','0.64','0.32'):
        repeat = 'nemo-independent-'+channel+'-'+latency
        if (channel,latency)==('nsf-mhm','30.4'):
            repeat += '-tiled'
        primary = 'nemo-sdm-tiled' if (channel,latency)==('sdm','30.4') else 'nemo-'+channel+'-'+latency
        jobs.append(('nemotron',channel,primary,repeat))
parser = argparse.ArgumentParser()
parser.add_argument('--only', nargs='+', choices=[job[3] for job in jobs], help='monitor only these independent runs')
parser.add_argument('--models', nargs='+', choices=('diarizen','diarizen-v2','nemotron'))
parser.add_argument('--wait-inputs', action='store_true', help='Defer a corpus while its original audio is being restored.')
parser.add_argument('--gpu-lock',type=Path,default=root/'large-gpu.lock',help='GPU lease used for the selected independent runs')
args = parser.parse_args()
if args.only:
    jobs = [job for job in jobs if job[3] in args.only]
if args.models:
    jobs = [job for job in jobs if job[0] in args.models]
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


def launch(model,channel,primary,repeat):
    if measured(model,channel,out/primary) is None:return False
    dest=out/repeat
    if measured(model,channel,dest) is not None:return True
    if args.wait_inputs and model.startswith('diarizen'):
        if channel in ('ramc','msdwild'):
            manifest=root/'data/diarization-benchmarks'/channel/'manifest.json'
            if not manifest.is_file():return False
            rows=json.loads(manifest.read_text())
            assert len(rows)=={'ramc':43,'msdwild':490}[channel]
            if not all(Path(r['file']).is_file() and Path(r['ref']).is_file() for r in rows):return False
        if channel=='voxconverse':
            corpus=root/'data/voxconverse'
            if not (corpus/'manifest.json').is_file():return False
            rows=json.loads((corpus/'manifest.json').read_text())
            assert len(rows)==232
            if not all((corpus/'audio'/(r['uid']+'.flac')).is_file() for r in rows):return False
    run_lock = dest/'.run.lock'
    if model.startswith('diarizen') and run_lock.is_file():
        with run_lock.open('a') as guard:
            try:
                fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return False
    if model=='nemotron':
        py=root/'env/nemotron-independent/bin/python'
        latency = repeat.removesuffix('-tiled').rsplit('-',1)[1]
        command=[str(py),str(base/'recipes/nemotron.py'),channel,str(dest),'--latency',latency,'--feature-budget','3000']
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
