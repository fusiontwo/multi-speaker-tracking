"""Repeat each complete, verified DiCoW primary run once in its independent environment."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from dicow_runs import audit_native_ami, base, batch_layout, conditions, direct_run, native_path, predicted_path, primary_path, reference_path, restore_noise_inputs, root, verify_run

decoder=root/'env/dicow-independent/bin/python'
segmenter=root/'env/diarizen-independent/bin/python'
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',PYANNOTE_METRICS_ENABLED='0',TMPDIR='/dev/shm')
jobs=[(suffix,n,stem,mask) for _,suffix,n,_,_,stem in conditions for mask in (False,True)]

def logged(log,command,environment=env):
    with (root/'logs'/(log+'.log')).open('a') as stream:
        subprocess.run(list(map(str,command)),env=environment,stdout=stream,stderr=subprocess.STDOUT,check=True)

def infer_mixture_masks(ref, masks, count):
    logged(masks.name, [decoder,base/'recipes/dicow_mixture_masks.py',ref,masks,'--expected',count,'--worker-python',segmenter],
           dict(env,CUDA_VISIBLE_DEVICES=''))

def prepare_masks(suffix,n,ref,dest):
    known={'ami-sdm':('diarizen-independent-sdm-3','sdm_'),'nsf':('diarizen-independent-nsf','sdm_'),
           'ami-ihm':('diarizen-independent-dicow-ihm','ihm-mix_')}
    name,prefix=known.get(suffix,('dicow-independent-masks-'+suffix,''))
    masks=root/'outputs'/name
    manifest=predicted_path(suffix,independent=True)
    if suffix in ('ami-sdm','nsf') and not (masks/'dscore.txt').is_file():return None
    if suffix=='ami-ihm':
        receipt=masks/'recordings.json'
        if not receipt.is_file() or len(json.loads(receipt.read_text()))<n:
            cmd=['flock',root/'large-gpu.lock',segmenter,base/'recipes/ami.py','diarizen','ihm',masks,'--inference-only','--diarizen-batch','4']
            if (masks/'command.json').is_file():
                cmd.append('--resume')
            logged(name,cmd)
    if suffix not in known and not (masks/'recordings.json').is_file():
        infer_mixture_masks(ref,masks,n)
    records=json.loads((masks/'recordings.json').read_text())
    if len(records)!=n:return None
    logged('dicow-align-independent-'+suffix,[decoder,base/'recipes/dicow_diar_manifest.py',ref,masks,manifest,'--prefix',prefix])
    evidence=masks/'command.json'
    assert str(segmenter) in evidence.read_text()
    dest.mkdir(exist_ok=True)
    (dest/'mask-origin.json').write_text(json.dumps(dict(source_command=str(evidence),source_command_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
        manifest=str(manifest),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()),indent=2)+'\n')
    return manifest

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--prepare-mixture-masks',action='store_true',
                    help='Run the independent CPU diarizer on the verified mixture rosters while GPU decoding proceeds.')
parser.add_argument('--only',nargs='+',metavar='SPLIT:oracle|diar',
                    help='Limit the work to these conditions, for example lsmix-2:diar. With --prepare-mixture-masks only the split name is used.')
args=parser.parse_args()
wanted={tuple(item.split(':')) for item in args.only or []}
assert all(len(item)==2 and item[1] in ('oracle','diar') and item[0] in {c[1] for c in conditions} for item in wanted)
if args.prepare_mixture_masks:
    locked=json.loads((base/'evidence/inputs/dicow-direct-predicted-roster.json').read_bytes())
    for _,suffix,n,_,_,stem in conditions:
        if not suffix.startswith(('lsmix-','libri2-','libri3-')):
            continue
        if wanted and suffix not in {item[0] for item in wanted}:
            continue
        ref=reference_path(stem)
        identity=json.loads(predicted_path(suffix).with_name(predicted_path(suffix).name+'.receipt.json').read_bytes())
        assert identity['reference_sha256']==hashlib.sha256(ref.read_bytes()).hexdigest()
        assert locked[suffix]['cuts']==n and locked[suffix]['direct_cutset_sha256']==identity['output_sha256']
        restore_noise_inputs(suffix,ref,decoder)
        infer_mixture_masks(ref,root/'outputs'/('dicow-independent-masks-'+suffix),n)
    raise SystemExit(0)

lock=(root/os.environ.get('DICOW_REPEAT_LOCK','dicow-repeat.lock')).open('a')  # one name per worker of tools/night_dicow_worker.py
fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
if wanted:
    jobs=[job for job in jobs if (job[0],'diar' if job[3] else 'oracle') in wanted]
    assert len(jobs)==len(wanted)
while jobs:
    pending=[]
    for suffix,n,stem,mask in jobs:
        source=direct_run(suffix) if mask else primary_path(suffix,False)
        ref=reference_path(stem)
        score=verify_run(source,ref,n,'dicow-paper',mask)
        if score is None or not batch_layout(source,predicted_path(suffix) if mask else ref,mask)['order_matches']:
            pending.append((suffix,n,stem,mask))
            continue
        name='dicow-independent-'+suffix+'-'+('diar' if mask else 'oracle')
        dest=direct_run(suffix,True) if mask else native_path(root/'outputs'/name)
        if verify_run(dest,ref,n,'dicow-independent',mask) is not None:
            audit_native_ami(suffix,mask,repeat=True,direct=mask)
            continue
        restore_noise_inputs(suffix, ref, decoder)
        cmd=[decoder,base/'recipes/dicow_batches.py',ref,dest,'--expected',n,'--group-size',1 if n<=160 else 32]
        if suffix in ('ami-ihm','ami-sdm'):
            cmd.append('--whole-benchmark-lease')
        if mask:
            aligned=prepare_masks(suffix,n,ref,dest)
            if aligned is None:
                pending.append((suffix,n,stem,mask))
                continue
            cmd.extend(['--diarization',aligned])
        logged(name,cmd)
        assert verify_run(dest,ref,n,'dicow-independent',mask) is not None
        audit_native_ami(suffix,mask,repeat=True,direct=mask)
        subprocess.run(['python',base/'tools/results.py','--model','dicow'],check=True)
    jobs=pending
    if jobs:time.sleep(45)
