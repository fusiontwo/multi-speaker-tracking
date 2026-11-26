"""Checkpoint official DiCoW prediction_step returns within a single raw-inference environment."""
from collections.abc import Mapping
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np
import torch
import yaml


def sha(path):
    with path.open('rb') as data:
        return hashlib.file_digest(data,'sha256').hexdigest()


def write(path,value):
    pending=path.with_suffix('.pending')
    pending.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    pending.replace(path)


def input_signature(value):
    if isinstance(value,torch.Tensor):
        data=value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        return dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(memoryview(data)).hexdigest())
    if isinstance(value,Mapping):
        return {k:input_signature(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [input_signature(v) for v in value]
    if value is None or isinstance(value,(str,float,bool,int)):
        return value
    raise TypeError(type(value))


def identity(work,trainer):
    config_file,=work.glob('outputs/*/*/.hydra/config.yaml')
    config=yaml.safe_load(config_file.read_bytes())
    assert config['training']['per_device_eval_batch_size']==2 and config['training']['generation_num_beams']==5
    assert config['training']['decode_only'] and not config['training']['do_train']
    assert trainer.args.world_size==1 and not trainer.model.training
    assert config['decoding']['decoding_ctc_weight']==.2
    for key in ('dev_cutsets','eval_cutsets','dev_diar_cutsets','eval_diar_cutsets'):
        paths=config['data'].get(key)
        if isinstance(paths,list):
            members=[]
            for p in paths:
                with gzip.open(p,'rb') as data:
                    members.append(hashlib.file_digest(data,'sha256').hexdigest())
            config['data'][key]=members
    runtime=json.loads((work/'runtime.json').read_bytes())
    model=Path(config['model']['whisper_model'])
    checkpoint=sha(model/'model.safetensors')
    locked=json.loads((Path(__file__).resolve().parents[1]/'locks/hub.json').read_bytes())['dicow']
    assert checkpoint==locked['files']['model.safetensors']['sha256'] and runtime['weights']==locked['revision']
    return dict(configuration=config,runtime=runtime,checkpoint_sha256=checkpoint,
                device=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                wrapper_sha256=sha(Path(__file__)),trainer_sha256=sha(Path(runtime['source'])/'src/utils/trainers.py'))


def install(folder):
    from utils.trainers import CustomTrainer
    work=Path(os.environ['EXPERIMENT_PATH'])
    compare_from=os.environ.get('DICOW_PILOT_REDECODE_FROM')
    original=CustomTrainer.prediction_step
    step=0
    trace=work/'batch-origins.jsonl'

    def prediction(trainer,model,inputs,prediction_loss_only,ignore_keys=None,**kwargs):
        nonlocal step
        if step==0:
            signature=identity(work,trainer)
            origin=folder/'identity.json'
            if origin.exists():
                assert json.loads(origin.read_bytes())==signature
            else:
                write(origin,signature)
        key=dict(index=step,inputs=input_signature(inputs),kwargs=input_signature(kwargs),
                 generation=trainer.model.generation_config.to_dict(),ignore_keys=ignore_keys,
                 prediction_loss_only=prediction_loss_only)
        key=json.loads(json.dumps(key,sort_keys=True,default=str))
        assert not prediction_loss_only
        meta=folder/f'{step:05d}.json'
        data=meta.with_suffix('.npz')
        existing=None
        if meta.is_file():
            existing=json.loads(meta.read_bytes())
            assert existing['request']==key and existing['sha256']==sha(data)
        if existing is None or (compare_from is not None and step>=int(compare_from)):
            cpu_rng=torch.random.get_rng_state()
            cuda_rng=torch.cuda.get_rng_state()
            loss,tokens,labels=original(trainer,model,inputs,prediction_loss_only,ignore_keys,**kwargs)
            assert loss is None and labels is not None and tokens is not None
            assert torch.equal(cpu_rng,torch.random.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state())
            assert tokens.dtype==labels.dtype==torch.int64
            assert tokens.device==labels.device==trainer.args.device
            arrays=dict(tokens=tokens.detach().cpu().numpy(),labels=labels.detach().cpu().numpy())
            if existing:
                with np.load(data,allow_pickle=False) as saved:
                    assert all(np.array_equal(saved[k],v) for k,v in arrays.items())
            else:
                pending=data.with_suffix('.pending')
                with pending.open('wb') as stream:
                    np.savez_compressed(stream,**arrays)
                pending.replace(data)
                write(meta,dict(request=key,sha256=sha(data),raw_run=str(work)))
            mode='raw'
        else:
            inputs.pop('labels')
            with np.load(data,allow_pickle=False) as saved:
                tokens,labels=[torch.from_numpy(saved[k]).to(trainer.args.device) for k in ('tokens','labels')]
            loss=None
            mode='same-environment recovery'
        with trace.open('a') as stream:
            stream.write(json.dumps(dict(batch=step,mode=mode,receipt_sha256=sha(meta),source=json.loads(meta.read_bytes())['raw_run']))+'\n')
        step+=1
        return loss,tokens,labels
    CustomTrainer.prediction_step=prediction


if __name__=='__main__':
    script=Path(sys.argv.pop(1)).resolve()
    sys.argv[0]=str(script)
    sys.path[0]=str(script.parent)
    folder=Path(os.environ['DICOW_BATCH_CHECKPOINTS'])
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        install(folder)
        runpy.run_path(str(script),run_name='__main__')
