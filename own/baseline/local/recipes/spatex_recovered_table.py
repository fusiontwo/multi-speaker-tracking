"""Run the released SPATEX table scorer and preserve its native waveform outputs."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
source=root/'src/spatex'
sys.path.insert(0,str(source))
from src.training import eval as upstream, run_testsets


def sha(path):
    with path.open('rb') as stream:
        result=hashlib.sha256()
        for block in iter(lambda:stream.read(1<<20),b''):result.update(block)
        return result.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)


def resume_first_batch(dest,cfg):
    pilot=dest.parent/'8'
    completed=pilot/'completed.json'
    first=dest/'batches/000000.json'
    origin=dest/'reused-pilot.json'
    if not completed.is_file() or (first.is_file() and not origin.is_file()):
        return
    pilot_cfg=read(pilot/'command.json')
    command=cfg['command'].copy()
    for flag,old,new in [('--num_samples','500','8'),('--out_root',str(dest/'metrics'),str(pilot/'metrics')),
                         ('--detailed_out_root',str(dest/'per_scene'),str(pilot/'per_scene'))]:
        idx=command.index(flag)+1
        assert command[idx]==old
        command[idx]=new
    assert pilot_cfg==dict(cfg,command=command) and '--eval_batch_size' not in command
    sample_ids=[f'{i:06}' for i in range(8)]
    receipt=read(completed)
    batch_file=pilot/'batches/000000.json'
    batch=read(batch_file)
    assert batch['ids']==sample_ids and receipt['scenes']==8
    assert receipt['command_sha256']==batch['command_sha256']==sha(pilot/'command.json')
    assert sha(pilot/receipt['csv'])==receipt['csv_sha256']
    assert set(receipt['waveforms'])==set(batch['waveforms'])==set(sample_ids)
    for uid in sample_ids:
        src=pilot/'waveforms'/(uid+'.npz')
        dst=dest/'waveforms'/src.name
        record=receipt['waveforms'][uid]
        assert sha(src)==record['file_sha256']==batch['waveforms'][uid]
        with np.load(src,allow_pickle=False) as fp:
            wave=fp['output']
            assert wave.dtype==np.float32 and list(wave.shape)==record['shape']
            assert hashlib.sha256(wave.tobytes()).hexdigest()==record['sha256']
        if dst.exists():assert sha(dst)==record['file_sha256']
        else:os.link(src,dst)
    batch['command_sha256']=sha(dest/'command.json')
    provenance=dict(pilot=str(pilot),completed_sha256=sha(completed),batch_sha256=sha(batch_file),
                    full_command_sha256=batch['command_sha256'],ids=sample_ids)
    if origin.exists():assert read(origin)==provenance
    else:save(origin,provenance)
    if first.exists():assert read(first)==batch
    else:save(first,batch)


def run(args):
    data=root/'outputs/spatex-recovered-seed/data'
    scenes=data/'seg_2s'/args.subset
    manifest_count=500 if args.default_batch else args.count
    inputs=data.parent/(args.subset+f'-{manifest_count}-inputs.json')
    files=read(inputs)['sha256']
    if args.default_batch:
        assert len(files)==500 and args.count in (8,500)
        files={f'{i:06}':files[f'{i:06}'] for i in range(args.count)}
    assert len(files)==args.count
    for uid,values in files.items():
        paths=[scenes/'meta'/(uid+'.json')]+[scenes/r/(uid+'.wav') for r in ('target','enrollment','mixture')]
        assert [sha(p) for p in paths]==values
    checkpoint=source/'experiments/spatex_variable/85.pt'
    ck=read(base/'evidence/inputs/spatex-published-scenes.json')['model_sha256']
    rev=read(base/'locks/sources.json')['spatex']['commit']
    assert sha(checkpoint)==ck and subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip()==rev
    subprocess.run(['git','-C',source,'diff','--quiet',rev,'--','src','configs'],check=True)
    expected=root/'env'/('spatex-gpu' if args.device=='cuda' else 'spatex')/'bin/python'
    assert sys.executable==str(expected)
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('The independent CUDA evaluation requires a visible GPU.')
    if args.device=='cuda' and args.fraction:
        torch.cuda.set_per_process_memory_fraction(args.fraction)
    branch='table-default-batch-' if args.default_batch else 'table-'
    dest=data.parent/(branch+args.device)/args.subset/str(args.count)
    waves=dest/'waveforms'
    waves.mkdir(parents=True,exist_ok=True)
    command=['spatex_variable','--testset_root',str(data),'--segment','seg_2s','--subsets',args.subset,
             '--num_samples',str(args.count),'--n_workers','0','--eval_batch_size','2','--checkpoint','85.pt',
             '--paper_metrics','--out_root',str(dest/'metrics'),'--detailed','--detailed_out_root',str(dest/'per_scene')]
    if args.default_batch:
        assert read(source/'configs/spatex_variable.json')['eval_batch_size']==8
        i=command.index('--eval_batch_size')
        del command[i:i+2]
    if args.device=='cuda':command+=['--use_cuda','--gpu_ids','0']
    cfg=dict(python=sys.executable,torch=torch.__version__,device=args.device,source_commit=rev,checkpoint_sha256=ck,
             input_hash_manifest=sha(inputs),configuration_sha256=sha(source/'configs/spatex_variable.json'),command=command)
    with (dest/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (dest/'command.json').is_file():assert read(dest/'command.json')==cfg
        else:save(dest/'command.json',cfg)
        completed=dest/'completed.json'
        scoring=dest
        if completed.is_file():
            receipt=read(dest/'completed.json')
            assert sha(dest/receipt['csv'])==receipt['csv_sha256'] and set(receipt['waveforms'])==set(files)
            assert all(sha(waves/(uid+'.npz'))==r['file_sha256'] for uid,r in receipt['waveforms'].items())
            if not args.check_recovery:return
            scoring=dest/'recovery-check'
            command=command.copy()
            for flag,name in [('--out_root','metrics'),('--detailed_out_root','per_scene')]:
                command[command.index(flag)+1]=str(scoring/name)
        elif args.check_recovery:
            raise ValueError('Run raw inference before verifying recovery.')
        captured={}
        unpack=upstream.unpack_batch
        paper=upstream.reference_channel_paper_metrics
        load_checkpoint=upstream.utils.load_checkpoint
        batches=dest/'batches'
        batches.mkdir(exist_ok=True)
        if args.default_batch and args.count==500:
            resume_first_batch(dest,cfg)
        state={}
        ids=[]
        def unpack_batch(*a,**kw):
            batch=unpack(*a,**kw)
            ids[:]=[str(m['sample_id']) for m in batch[-1]]
            return batch
        def load_with_recovery(path,model,*a,**kw):
            restored=load_checkpoint(path,model,*a,**kw)
            native=model.forward
            def forward(mixture,*inputs,**kwargs):
                assert ids and len(ids)==mixture.shape[0]
                record=batches/(ids[0]+'.json')
                if record.exists():
                    saved=read(record)
                    assert saved['command_sha256']==sha(dest/'command.json') and saved['ids']==ids
                    outputs=[]
                    for idx,uid in enumerate(ids):
                        wave_file=waves/(uid+'.npz')
                        assert sha(wave_file)==saved['waveforms'][uid]
                        with np.load(wave_file,allow_pickle=False) as fp:
                            wave=torch.from_numpy(fp['output'])
                        n=wave.shape[0]
                        assert kwargs['mic_mask'][idx].tolist()==[1.]*n+[0.]*(mixture.shape[1]-n)
                        outputs.append(torch.nn.functional.pad(wave,(0,0,0,mixture.shape[1]-n)))
                    dtype=getattr(torch,saved['output_dtype'])
                    value=torch.stack(outputs).to(mixture.device,dtype=dtype)
                    loss=torch.tensor(saved['loss'],device=mixture.device,dtype=getattr(torch,saved['loss_dtype']))
                    assert list(loss.shape)==saved['loss_shape']
                else:
                    if args.check_recovery:
                        raise ValueError(f'Missing verified raw batch {ids} for recovery.')
                    value,loss=native(mixture,*inputs,**kwargs)
                    for idx in range(len(ids)):
                        assert not torch.count_nonzero(value[idx][kwargs['mic_mask'][idx]==0])
                state.update(output_dtype=str(value.dtype).split('.')[-1],loss_dtype=str(loss.dtype).split('.')[-1],
                             loss=loss.detach().cpu().tolist(),loss_shape=list(loss.shape))
                return value,loss
            model.forward=forward
            return restored
        def paper_metrics(mixed,output,target,*a,**kw):
            assert len(ids)==len(output)
            for uid,estimate in zip(ids,output):
                assert uid in files and uid not in captured
                n=read(scenes/'meta'/(uid+'.json'))['n_valid_mics']
                wave=estimate.detach().float().cpu().numpy()
                assert wave.ndim==2 and wave.shape[0]>=n and wave.shape[1]==16000
                wave=np.ascontiguousarray(wave[:n])
                assert np.isfinite(wave).all()
                path=waves/(uid+'.npz')
                if path.exists():
                    with np.load(path,allow_pickle=False) as old:assert np.array_equal(old['output'],wave)
                else:
                    temporary=path.with_suffix('.pending')
                    with temporary.open('wb') as file:np.savez_compressed(file,output=wave)
                    temporary.replace(path)
                captured[uid]=dict(shape=list(wave.shape),sha256=hashlib.sha256(wave.tobytes()).hexdigest(),file_sha256=sha(path))
            record=batches/(ids[0]+'.json')
            payload=dict(ids=list(ids),command_sha256=sha(dest/'command.json'),
                         waveforms={uid:captured[uid]['file_sha256'] for uid in ids},**state)
            if record.exists():assert read(record)==payload
            else:save(record,payload)
            return paper(mixed,output,target,*a,**kw)
        os.chdir(source)
        with patch.object(sys,'argv',['run_testsets',*command]),patch.object(upstream,'unpack_batch',unpack_batch), \
                patch.object(upstream.utils,'load_checkpoint',load_with_recovery), \
                patch.object(upstream,'reference_channel_paper_metrics',paper_metrics):
            run_testsets.main()
        p=scoring/'per_scene/seg_2s'/args.subset/'spatex_variable/per_sample.csv'
        with p.open() as fp:rows=list(csv.DictReader(fp))
        assert len(rows)==len(files) and {r['sample_id'] for r in rows}==set(captured)==set(files)
        if args.check_recovery:
            metrics_name=args.subset+'.txt'
            assert run_testsets._read_subset_file(scoring/'metrics'/metrics_name)==run_testsets._read_subset_file(dest/'metrics'/metrics_name)
            assert receipt['csv_sha256']==sha(p) and receipt['waveforms']==captured
            save(scoring/'comparison.json',dict(scenes=len(rows),native_receipt_sha256=sha(completed),
                                                restored_csv_sha256=sha(p),identical_metrics_including_loss=True))
        else:
            save(completed,dict(scenes=len(rows),command_sha256=sha(dest/'command.json'),csv=str(p.relative_to(dest)),
                                csv_sha256=sha(p),waveforms=captured))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('subset',choices=['1_4ch_fixed','3_var_match','4_var_unmatch'])
    p.add_argument('--count',type=int,choices=[1,8,500],required=True)
    p.add_argument('--device',choices=['cpu','cuda'],required=True)
    p.add_argument('--fraction',type=float)
    p.add_argument('--check-recovery',action='store_true',help='Verify completed batch restoration against the original table.')
    p.add_argument('--default-batch',action='store_true',help='Use the released evaluation batch size on the pilot or the full split.')
    args=p.parse_args()
    if args.count==8 and not args.default_batch:p.error('--count 8 requires --default-batch')
    if args.count==1 and args.default_batch:p.error('--default-batch requires --count 8 or 500')
    run(args)
