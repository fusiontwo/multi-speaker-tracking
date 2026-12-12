"""Reuse only verified raw SPATEX waveforms from the same interrupted evaluation."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):
            digest.update(block)
    return digest.hexdigest()


def write(path,record):
    pending=path.with_suffix('.pending')
    pending.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    pending.replace(path)


class VerifiedPilot(Exception):
    pass


@contextmanager
def resume(upstream,origin,destination,pilot):
    cfg=json.loads(origin.read_bytes())
    assert sys.executable==cfg['python']
    assert sha(Path(cfg['checkpoint']))==cfg['checkpoint_sha256']
    source=Path(cfg['waveforms'])
    assert source.resolve()==(origin.parent/'waveforms').resolve()
    args=sys.argv[1:]
    assert args[0]=='spatex_variable' and args[args.index('--device')+1]=='cpu'
    for flag,k in [('--pretrain_path','checkpoint'),('--testset','testset'),('--label_cache','labels')]:
        assert Path(args[args.index(flag)+1]).resolve()==Path(cfg[k]).resolve()
    for flag,value in [('--offsets','0'),('--batch_size','2'),('--num_samples','500'),('--n_workers','0')]:
        assert args[args.index(flag)+1]==value
    assert sha(Path(cfg['labels']))==cfg['labels_sha256']
    command=origin.parent/'command.json'
    assert sha(command)==cfg['command_sha256']
    runtime=origin.parent.parent/'command.json'
    assert sha(runtime)==cfg['input_receipt_sha256']
    checked=json.loads(runtime.read_bytes())
    for name,expected in checked['files'].items():
        assert sha(Path(cfg['testset'])/name)==expected
    capture={}
    report=dict(origin_sha256=sha(origin),environment=sys.executable,previous_raw=[],new_raw=[])
    unpack=upstream.unpack_batch
    loader=upstream.utils.load_checkpoint
    def unpack_batch(*args,**kwargs):
        values=unpack(*args,**kwargs)
        capture['ids']=[str(row['sample_id']) for row in values[-1]]
        return values

    def load_checkpoint(checkpoint,model,*args,**kwargs):
        assert Path(checkpoint).resolve()==Path(cfg['checkpoint']).resolve()
        result=loader(checkpoint,model,*args,**kwargs)
        original=model.forward
        def forward(mixture,*args,**kwargs):
            ids=capture.pop('ids')
            assert len(ids)==len(mixture) and len(set(ids))==len(ids)
            assert [int(i) for i in ids]==list(range(int(ids[0]),int(ids[0])+len(ids))) and int(ids[0])%2==0
            recovered={}
            for i,uid in enumerate(ids):
                if uid not in cfg['files']:
                    continue
                path=source/(uid+'.npz')
                assert sha(path)==cfg['files'][uid]
                with np.load(path,allow_pickle=False) as arr:
                    assert set(arr.files)=={'output','mic_mask'}
                    pcm=torch.from_numpy(arr['output'])
                    assert pcm.shape==mixture[i].shape and pcm.dtype==mixture.dtype
                    assert torch.equal(torch.from_numpy(arr['mic_mask']),kwargs['mic_mask'][i].cpu())
                    recovered[uid]=pcm
            if pilot or len(recovered)!=len(ids):
                values=original(mixture,*args,**kwargs)
                for i,uid in enumerate(ids):
                    if uid in recovered:
                        assert torch.equal(recovered[uid],values[0][i].cpu()),uid
                if pilot:
                    assert ids==['000000','000001'] and recovered.keys()==set(ids)
                    write(destination,dict(origin_sha256=sha(origin),environment=sys.executable,actual_batch=ids,
                                           waveform_sha256={u:cfg['files'][u] for u in ids},
                                           identical_float32_samples=sum(x.numel() for x in recovered.values())))
                    raise VerifiedPilot
                report['new_raw'].extend(ids)
            else:
                values=(torch.stack([recovered[u] for u in ids]),None)
                report['previous_raw'].extend(ids)
            write(destination,report)
            return values
        model.forward=forward
        return result

    with patch.object(upstream,'unpack_batch',unpack_batch),patch.object(upstream.utils,'load_checkpoint',load_checkpoint):
        yield
    all_ids=set(report['new_raw'])|set(report['previous_raw'])
    assert len(report['new_raw'])+len(report['previous_raw'])==len(all_ids)==500
