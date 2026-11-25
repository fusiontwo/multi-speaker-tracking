"""Repeat whole raw AISHELL/Podcast conditions that meet all three Appendix A.2 metrics."""
import fcntl
import os
import subprocess
import time
from moss_runs import base,root,output,read_run,matches

decoder=root/'env/moss-independent/bin/python'
env=dict(os.environ,MOSS_PYTHON=str(decoder),HF_HUB_OFFLINE='1',HF_HUB_CACHE=str(root/'hub'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
lock=(root/'moss-repeat.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
jobs={'aishell':'moss-aishell-2','google':'moss-google'}
while jobs:
    for dataset,primary in list(jobs.items()):
        mean=dataset=='aishell'
        first=read_run(output/primary,dataset,'moss',mean)
        if first is None:continue
        dest=output/('moss-'+dataset+'-independent')
        if matches(first,dataset) and not read_run(dest,dataset,'moss-independent',mean):
            with (root/'logs'/(dest.name+'.log')).open('a') as log:
                def run(cmd):subprocess.run(list(map(str,cmd)),stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
                if mean:
                    run(['bash',base/'recipes/moss_aishell.sh',dest])
                else:
                    for start in range(25):
                        run(['flock',root/'large-gpu.lock',decoder,base/'recipes/moss_release_eval.py',dataset,dest,'--start',start,'--count',1])
                run([decoder,base/'recipes/moss_release_eval.py',dataset,dest,'--score']+(['--channel-mean'] if mean else []))
                read_run(dest,dataset,'moss-independent',mean)
        del jobs[dataset]
    if jobs:time.sleep(45)
