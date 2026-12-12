"""Restore the admitted prefix and call the pinned native prediction step only for missing batches."""
import fcntl,json,os,runpy,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'recipes'))
import dicow_batch_checkpoints as ck
from utils.trainers import CustomTrainer
from torch.utils.data._utils.fetch import _MapDatasetFetcher
import numpy as np
import torch
folder=Path(os.environ['DICOW_BATCH_CHECKPOINTS'])
work=Path(os.environ['EXPERIMENT_PATH'])
original=CustomTrainer.prediction_step
step=0

native_fetch=_MapDatasetFetcher.fetch
def fetch(fetcher,indices):
    # The registered map-style eval set is the natural 777-stream order.
    if fetcher.auto_collation and len(fetcher.dataset)==777 and len(indices)==2:
        a,b=map(int,indices)
        if a%2==0 and b==a+1 and a//2<386:
            return {'restored_indices':torch.tensor([a,b],dtype=torch.long)}
    return native_fetch(fetcher,indices)

def predict(trainer,model,inputs,prediction_loss_only,ignore_keys=None,**kwargs):
    global step
    if step==0:
        assert ck.identity(work,trainer)==json.loads((folder/'identity.json').read_bytes())
    i=step
    step+=1
    meta=folder/f'{i:05d}.json'
    payload=meta.with_suffix('.npz')
    marker=inputs.get('restored_indices')
    if marker is not None:
        assert i<386 and marker.tolist()==[2*i,2*i+1]
        assert not trainer.args.include_for_metrics and not prediction_loss_only
        m=json.loads(meta.read_bytes())
        assert m['request']['index']==i
        with np.load(payload,allow_pickle=False) as z:
            tokens,labels=[torch.from_numpy(z[n]).to(trainer.args.device) for n in ('tokens','labels')]
        assert len(tokens)==len(labels)==2
        return None,tokens,labels
    key=dict(index=i,inputs=ck.input_signature(inputs),kwargs=ck.input_signature(kwargs),
             generation=trainer.model.generation_config.to_dict(),ignore_keys=ignore_keys,prediction_loss_only=prediction_loss_only)
    key=json.loads(json.dumps(key,sort_keys=True,default=str))
    if meta.is_file():
        m=json.loads(meta.read_bytes())
        assert m['request']==key
        with np.load(payload,allow_pickle=False) as z:
            tokens,labels=[torch.from_numpy(z[n]).to(trainer.args.device) for n in ('tokens','labels')]
        inputs.pop('labels')
        return None,tokens,labels
    assert 386<=i<389 and not prediction_loss_only
    cpu=torch.random.get_rng_state()
    gpu=torch.cuda.get_rng_state()
    loss,tokens,labels=original(trainer,model,inputs,prediction_loss_only,ignore_keys,**kwargs)
    assert loss is None and tokens.dtype==labels.dtype==torch.int64
    assert torch.equal(cpu,torch.random.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
    with payload.with_suffix('.pending').open('wb') as f:
        np.savez_compressed(f,tokens=tokens.detach().cpu().numpy(),labels=labels.detach().cpu().numpy())
        f.flush();os.fsync(f.fileno())
    payload.with_suffix('.pending').replace(payload)
    ck.write(meta,dict(request=key,sha256=ck.sha(payload),raw_run=str(work)))
    with (work/'batch-origins.jsonl').open('a') as f:
        f.write(json.dumps(dict(batch=i,mode='raw',source=str(work),receipt_sha256=ck.sha(meta)))+'\n')
        f.flush();os.fsync(f.fileno())
    return loss,tokens,labels

with (folder/'.lock').open('a') as lease:
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    _MapDatasetFetcher.fetch=fetch
    CustomTrainer.prediction_step=predict
    script=Path(sys.argv.pop(1)).resolve()
    sys.argv[0]=str(script)
    sys.path[0]=str(script.parent)
    runpy.run_path(str(script),run_name='__main__')
    assert step==389
