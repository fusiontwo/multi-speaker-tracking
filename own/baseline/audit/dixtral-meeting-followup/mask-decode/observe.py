"""Observe the released generation and retain native scoring-entry hypotheses."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time
from importlib.metadata import version
import numpy as np
import torch

out = Path(os.environ['EXPERIMENT_PATH'])
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
assert not torch.cuda.is_available() and len(os.sched_getaffinity(0))==2
import train
from models.dixtral.modeling_dixtral import DixtralForConditionalGeneration
from utils.evaluation import process_session

calls=[]
arm_index=0
names=['native','turn','word']
generate = DixtralForConditionalGeneration.generate
def save(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')
def traced_generate(self,*args,**kwargs):
    name=names[arm_index]
    batch=len(calls)
    cfg=self.generation_config
    assert not args and not cfg.do_sample and cfg.max_new_tokens==96 and cfg.num_beams==1
    assert not self.training and next(self.parameters()).device.type=='cpu'
    assert set(kwargs).isdisjoint({'labels','idxs'})
    print(f'MASK_DECODE {name} batch {batch} generating',flush=True)
    tensor_hashes={}
    options={}
    for key,val in kwargs.items():
        if isinstance(val,torch.Tensor):
            assert val.device.type=='cpu'
            buf=val.detach().contiguous().view(torch.uint8).numpy()
            tensor_hashes[key]={'sha256':hashlib.sha256(buf.tobytes()).hexdigest(),'shape':list(val.shape),'dtype':str(val.dtype)}
        else:
            options[key]=str(val)
    mask=kwargs['stno_mask'].detach().float().numpy()
    assert mask.shape[1:]==(4,1500) and np.all((mask==0)|(mask==1)) and np.all(mask.sum(axis=1)==1)
    np.savez_compressed(out/f'{name}-batch-{batch}-stno.npz',classes=mask.argmax(axis=1).astype('uint8'))
    start=time.monotonic()
    result=generate(self,*args,**kwargs)
    seq=result if isinstance(result,torch.Tensor) else result.sequences
    prompt=kwargs['input_ids']
    assert torch.equal(seq[:,:prompt.shape[1]],prompt)
    eos=cfg.eos_token_id
    eos=[eos] if isinstance(eos,int) else eos
    rows=[]
    for tokens in seq[:,prompt.shape[1]:].tolist():
        end=next((i for i,t in enumerate(tokens) if t in eos),None)
        rows.append(dict(ids=tokens if end is None else tokens[:end+1],eos=end is not None))
    calls.append(dict(inputs=tensor_hashes,options=options,generated=rows,raw_sequences=seq.tolist(),
                      wall_seconds=time.monotonic()-start,dtype=str(next(self.parameters()).dtype),
                      max_new_tokens=cfg.max_new_tokens,num_beams=cfg.num_beams,do_sample=cfg.do_sample))
    print(f'MASK_DECODE {name} batch {batch} returned in {time.monotonic()-start:.1f}s',flush=True)
    return result

def save_hypotheses(pred,trainer,output_dir,text_norm,metrics_list=None,dataset=None,save_visualizations=True):
    global arm_index
    name=names[arm_index]
    assert trainer.metric_key_prefix.endswith('_'+name)
    tok=trainer.processing_class
    cuts=dataset.cset.to_eager()
    speakers=[]
    generated=[r for batch in calls for r in batch['generated']]
    for i,(labels,hyp) in enumerate(zip(pred.label_ids,pred.predictions)):
        cid,spk=tok.decode(np.where(labels==-100,tok.pad_token_id,labels),skip_special_tokens=True).split(',')
        row,=process_session(hyp.copy(),tok,spk,cuts[cid])
        speakers.append(dict(speaker=spk,cut=cid,official_text=row['text'],
                             continuation=tok.decode(generated[i]['ids'],skip_special_tokens=True),**generated[i]))
    assert len(speakers)==3 and len(calls)==2
    save(out/f'{name}-hypotheses.json',dict(speakers=speakers,batches=calls.copy()))
    calls.clear()
    print('MASK_DECODE sealed '+name,flush=True)
    arm_index+=1
    return {}

train.compute_longform_metrics=save_hypotheses
DixtralForConditionalGeneration.generate=traced_generate
save(out/'runtime.json',dict(packages={k:version(k) for k in ['torch','torchaudio','transformers','lhotse','meeteval']},
                             affinity=sorted(os.sched_getaffinity(0)),cuda_visible=os.environ['CUDA_VISIBLE_DEVICES'],
                             threads=torch.get_num_threads(),python=sys.executable))
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
assert arm_index==3 and not torch.cuda.is_initialized()
