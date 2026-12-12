"""Measure complete MOSS release benchmarks in the separately installed environment."""
import argparse
import fcntl
import json
import os
import subprocess
import time
from moss_runs import base,root,output,read_run,totals

decoder=root/'env/moss-independent/bin/python'
env=dict(os.environ,MOSS_PYTHON=str(decoder),HF_HUB_OFFLINE='1',HF_HUB_CACHE=str(root/'hub'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
parser=argparse.ArgumentParser()
parser.add_argument('--movies',action='store_true',help='Repeat Movies once and evaluate both distributed reference sets.')
parser.add_argument('--wait-for-podcast-audio',action='store_true',help='Start each Podcast recording when its original WAV is restored.')
args=parser.parse_args()
lock=(root/('moss-movies-repeat.lock' if args.movies else 'moss-repeat.lock')).open('a')
fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
jobs={'movies':'moss-movies-paper'} if args.movies else {'google':'moss-google','alimeeting':'moss-ali-mean'}
while jobs:
    for dataset,primary in list(jobs.items()):
        if dataset=='google' and args.wait_for_podcast_audio and not (root/'data/moss-google/validation/metadata.jsonl').is_file():
            continue
        first=read_run(output/primary,dataset,'moss')
        if first is None:continue
        dest=output/('moss-'+dataset+'-independent')
        if read_run(dest,dataset,'moss-independent') is None:
            with (root/'logs'/(dest.name+'.log')).open('a') as log:
                def run(cmd):subprocess.run(list(map(str,cmd)),stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
                batch=32 if dataset=='movies' else 1
                podcast_files=[]
                if args.wait_for_podcast_audio and dataset=='google':
                    folder=root/'data/moss-google/validation'
                    metadata = folder/'metadata.jsonl'
                    while not metadata.is_file():
                        time.sleep(30)
                    podcast_files=[folder/json.loads(line)['file_name'] for line in metadata.read_text().splitlines()]
                    assert len(podcast_files)==totals['google']
                pending=set(map(int,subprocess.check_output([decoder,base/'recipes/moss_release_eval.py',
                                                            dataset,dest,'--list-pending'],env=env,text=True).split()))
                for start in range(0,totals[dataset],batch):
                    if pending.isdisjoint(range(start,min(start+batch,totals[dataset]))):
                        continue
                    if podcast_files:
                        while not podcast_files[start].is_file():
                            time.sleep(30)
                    run(['flock',root/'large-gpu.lock',decoder,base/'recipes/scheduled_gpu.py',decoder,
                         base/'recipes/moss_release_eval.py',dataset,dest,'--start',start,'--count',batch])
                run([decoder,base/'recipes/moss_release_eval.py',dataset,dest,'--score'])
                read_run(dest,dataset,'moss-independent')
        if dataset=='movies' and read_run(dest,dataset,'moss-independent',untimed=True) is None:
            with (root/'logs'/(dest.name+'.log')).open('a') as log:
                subprocess.run([decoder,base/'recipes/moss_release_eval.py',dataset,dest,'--score','--movies-untimed'],
                               stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
            read_run(dest,dataset,'moss-independent',untimed=True)
        del jobs[dataset]
    if jobs:time.sleep(45)
