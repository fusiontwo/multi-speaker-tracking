"""Copy native GPU generations and the original scorer inputs without changing generation or scoring."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
import torch
import numpy as np
from utils import evaluation
from utils.trainers import CustomTrainer
from models.dixtral.modeling_dixtral import DixtralForConditionalGeneration as Model

out=Path(os.environ['EXPERIMENT_PATH'])
pred_step=CustomTrainer.prediction_step
generation=Model.generate
process_session=evaluation.process_session
ctx={}
generated={}
scored={}

def append(path,row):
    with (out/path).open('a') as f:
        print(json.dumps(row,default=str),file=f,flush=True)

def step(self,model,inputs,*args,**kwargs):
    ctx['tok']=self.processing_class
    ctx['keys']=[tuple(self.processing_class.decode(r,skip_special_tokens=True).split(',')) for r in inputs['idxs']]
    return pred_step(self,model,inputs,*args,**kwargs)

def raw(self,*args,**kwargs):
    keys,tok=ctx['keys'],ctx['tok']
    assert not self.training and not self.generation_config.do_sample and next(self.parameters()).device.type=='cuda'
    prompt=kwargs['input_ids']
    inputs={}
    for name,tensor in kwargs.items():
        if torch.is_tensor(tensor):
            b=tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
            inputs[name]=dict(shape=list(tensor.shape),dtype=str(tensor.dtype),sha256=hashlib.sha256(b).hexdigest())
    returned=generation(self,*args,**kwargs)
    assert torch.equal(returned[:,:prompt.shape[1]],prompt)
    for key,ids,start in zip(keys,returned.tolist(),prompt.tolist(),strict=True):
        assert len(key)==2 and key not in generated
        continuation=ids[len(start):]
        if tok.eos_token_id in continuation:
            continuation=continuation[:continuation.index(tok.eos_token_id)+1]
        generated[key]=ids
        append('generated.jsonl',dict(cut=key[0],speaker=key[1],batch=keys,inputs=inputs,prompt=start,
            prompt_text=tok.decode(start,skip_special_tokens=False),returned=ids,continuation=continuation,
            raw=tok.decode(continuation,skip_special_tokens=True),max_new_tokens=self.generation_config.max_new_tokens))
    return returned

def score(tokens,tokenizer,speaker,cut,*args,**kwargs):
    key=(cut.id,str(speaker))
    assert key in generated and key not in scored
    saved=np.asarray(tokens).copy()
    result=list(process_session(tokens,tokenizer,speaker,cut,*args,**kwargs))
    scored[key]=True
    append('scorer-inputs.jsonl',dict(cut=key[0],speaker=key[1],input_ids=saved.tolist(),segments=result))
    return result

with patch.object(CustomTrainer,'prediction_step',step),patch.object(Model,'generate',raw),patch.object(evaluation,'process_session',score):
    sys.argv=sys.argv[1:]
    runpy.run_path(sys.argv[0],run_name='__main__')
assert set(generated)==set(scored) and len(generated)==6
