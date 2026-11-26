"""Verify the interrupted raw SPATEX prefix and compare a fresh native batch before its reuse."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from spatex_figure2 import base, root, source, scenes, checkpoint, checkpoint_hash, sha, read, write


def verify(name):
    fixed=name=='fixed'
    folder=root/'outputs'/('spatex-figure2-cpu' if fixed else 'spatex-matched-doa-independent')
    python=root/'env'/('spatex' if fixed else 'spatex-gpu')/'bin/python'
    dataset=scenes if fixed else scenes.with_name('3_var_match')
    dest=folder/'offset-+0'
    waves=dest/'waveforms'
    label=folder/'labels.csv'
    release=read(base/'locks/sources.json')['spatex']['commit']
    revision=subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip()
    assert revision==release
    subprocess.run(['git','-C',source,'diff','--quiet',release,'--','src','configs'],check=True)
    runtime=read(folder/'command.json')
    assert runtime['python']==str(python) and runtime['checkpoint_sha256']==checkpoint_hash==sha(checkpoint)
    assert runtime['source_commit']==release and len(runtime['files'])==2001
    for filename,digest in runtime['files'].items():
        assert sha(dataset/filename)==digest
    cmd=list(map(str,[python,base/'recipes/spatex_figure2.py','spatex_variable','--offsets',0,
                      '--pretrain_path',checkpoint,'--output_root',dest,'--project_root',source,
                      '--testset',dataset,'--num_samples',500,'--label_cache',label,'--device','cpu',
                      '--n_workers',0,'--batch_size',2]))
    command=read(dest/'command.json')
    assert command['command']==cmd and command['input_manifest_sha256']==sha(folder/'command.json')
    origin=dest/'raw-origin.json'
    if not origin.exists():
        index=base/'evidence/output-files.json'
        entries={r['file']:r for r in read(index)}
        signed={}
        for p in sorted(waves.glob('*.npz')):
            row=entries.get(str(p.relative_to(root)))
            if row is not None:
                assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256']
                signed[p.stem]=row['sha256']
        assert list(signed)==[f'{i:06d}' for i in range(len(signed))] and len(signed)>=2
        write(origin,dict(python=str(python),checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_hash,
                          source_commit=release,testset=str(dataset),labels=str(label),labels_sha256=sha(label),
                          command_sha256=sha(dest/'command.json'),input_receipt_sha256=sha(folder/'command.json'),
                          waveforms=str(waves),files=signed,output_index_sha256=sha(index)))
    result=dest/'raw-resume-pilot.json'
    if not result.is_file():
        with tempfile.TemporaryDirectory(dir=dest,prefix='.resume-pilot-') as work:
            control=cmd.copy()
            control[control.index('--output_root')+1]=work
            env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                     SPATEX_RAW_RECEIPT=str(origin),SPATEX_CHECK_RESUME_PILOT=str(result),
                     SPATEX_WAVEFORMS=str(Path(work)/'waveforms'))
            subprocess.run(control,cwd=source,env=env,check=True)
    pilot=read(result)
    assert pilot['origin_sha256']==sha(origin) and pilot['actual_batch']==['000000','000001']
    assert pilot['environment']==str(python) and pilot['identical_float32_samples']>0
    print(name,len(read(origin)['files']),pilot,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=('fixed','matched'))
    verify(p.parse_args().split)
