"""Run each publicly available Table 3 evaluation with the authors' decoder and scorer."""
import argparse
import fcntl
import gzip
import json
from pathlib import Path
import os
import subprocess
import time
from dixtral_asr_runs import base, root, datasets, native_batches, native_group, read_full, roster, run_paths, sha

p=argparse.ArgumentParser()
p.add_argument('datasets',nargs='+',choices=list(datasets))
p.add_argument('--independent',action='store_true')
p.add_argument('--pinned-runtime',action='store_true',help='Use the verified CUDA installation matching the official requirements.')
args=p.parse_args()
protocol=json.loads((base/'evidence/inputs/dixtral-asr-protocol.json').read_bytes())
for f,expected in protocol['weights'].items():
    assert sha(root/'models/dixtral'/f)==expected
for key in args.datasets:
    spec=protocol['table_3'][datasets[key]]
    manifest=root/'data/manifests'/spec['manifest']
    if 'cutset_sha256' not in spec:
        raise FileNotFoundError(f'An original verified evaluation manifest is required for {key}')
    assert sha(manifest)==spec['cutset_sha256']
    folder,environment=run_paths(key,args.independent,args.pinned_runtime)
    python=environment/'bin/python'
    env=dict(os.environ,DIXTRAL_PYTHON=str(python),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    if args.pinned_runtime:
        installation=json.loads((environment.parent/'runtime.json').read_bytes())
        assert installation['torch']==installation['torchaudio']=='2.10.0+cu128'
        # same interpreter: the runtime folder may be reached through the /dev/shm symlink (tools/relocate_shm.py)
        assert Path(installation['python']).resolve()==Path(python).resolve() and installation['cuda']=='12.8'
    folder.mkdir(exist_ok=True)
    cuts=roster(manifest)
    assert len(cuts)==spec['cuts']==len({c['id'] for c in cuts})
    group_size=32 if key.startswith('lsmix') else 1
    with (folder/'.decode.lock').open('a') as guard, (root/'large-gpu.lock').open('a') as gpu:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if read_full(key,args.independent,args.pinned_runtime) is not None:
            continue
        groups=[]
        errors=length=0
        lease_started=None
        lease_groups=0
        for start,end in native_batches(cuts,group_size):
            part=folder/f'group-{start:05d}'
            part.mkdir(exist_ok=True)
            attempts=sorted(part.glob('attempt-*'))
            complete=[a for a in attempts if (a/'completed.json').is_file()]
            assert len(complete)<=1
            if complete:
                attempt,=complete
            else:
                attempt=part/f'attempt-{len(attempts)+1:03d}'
                attempt.mkdir()
                reference=attempt/'reference.jsonl.gz'
                with gzip.open(reference,'wt') as stream:
                    for c in cuts[start:end]:
                        stream.write(json.dumps(c)+'\n')
                cmd=['bash',str(base/'recipes/dixtral_asr.sh'),str(reference),str(attempt)]
                if lease_started is None:
                    queued=time.monotonic()
                    fcntl.flock(gpu,fcntl.LOCK_EX)
                    lease_started=time.monotonic()
                    lease_groups=0
                    lease_wait=lease_started-queued
                with (attempt/'decode.log').open('x') as log:
                    process=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                lease_groups+=1
                elapsed=time.monotonic()-lease_started
                # The single-speaker split uses short, independent 32-recording groups.
                # Return the device between bounded runs so other evaluations keep progressing.
                release=key!='lsmix-1' or lease_groups>=16 or elapsed>=360 or end==len(cuts) or process.returncode!=0
                if release:
                    fcntl.flock(gpu,fcntl.LOCK_UN)
                    lease_started=None
                with (folder/'gpu-lease.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(start=start,end=end,groups_on_lease=lease_groups,
                        wait_seconds=lease_wait,elapsed_seconds=elapsed,released=release,returncode=process.returncode))+'\n')
                if process.returncode:
                    (attempt/'failed.json').write_text(json.dumps(dict(returncode=process.returncode,command=cmd))+'\n')
                    process.check_returncode()
            result=native_group(attempt,cuts[start:end],protocol['checkpoint_revision'],environment)
            receipt=attempt/'completed.json'
            if complete:
                assert json.loads(receipt.read_bytes())==result
            else:
                temp=receipt.with_suffix('.tmp')
                temp.write_text(json.dumps(result,indent=2)+'\n')
                temp.replace(receipt)
            groups.append(dict(start=start,stop=end,attempt=str(attempt.relative_to(folder))))
            errors+=result['counts']['cp_errors']
            length+=result['counts']['cp_length']
            print(key,end,len(cuts),flush=True)
        summary=dict(manifest_sha256=spec['cutset_sha256'],cuts=len(cuts),groups=groups,
                     cp_errors=errors,cp_length=length,cpWER_percent=100*errors/length)
        temp=folder/'score.pending'
        temp.write_text(json.dumps(summary,indent=2)+'\n')
        temp.replace(folder/'score.json')
        assert read_full(key,args.independent,args.pinned_runtime)==summary
        subprocess.run(['python',str(base/'tools/results.py'),'--model','dixtral'],check=True)
