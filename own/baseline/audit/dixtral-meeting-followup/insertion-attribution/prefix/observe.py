"""Observe the first target's true greedy tokens continuously on the full input."""
import json,os,runpy,sys,time
from pathlib import Path
import torch
from models.dixtral.modeling_dixtral import DixtralForConditionalGeneration
from utils.trainers import CustomTrainer
out=Path(os.environ['EXPERIMENT_PATH'])
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
assert not torch.cuda.is_available() and len(os.sched_getaffinity(0))==2
class TargetComplete(Exception):pass
class Stream:
    def __init__(self,prompt,tok):
        self.prompt=prompt
        self.tok=tok
        self.ids=[]
        self.started=time.monotonic()
        self.seen_prompt=False
    def put(self,value):
        if not self.seen_prompt:
            assert torch.equal(value,self.prompt.cpu())
            self.seen_prompt=True
            return
        self.ids.append(value.item())
        d=dict(cut='sdm_MTG_32069_sc_plaza_0-61',speaker='Beth',prompt_ids=self.prompt[0].tolist(),
               new_ids=self.ids,raw=self.tok.decode(self.ids,skip_special_tokens=True),
               eos=self.tok.eos_token_id in self.ids,elapsed=time.monotonic()-self.started)
        tmp=out/'latest.tmp'
        tmp.write_text(json.dumps(d)+'\n')
        tmp.replace(out/'raw.json')
        if len(self.ids) in (1,16,48,96):print('STREAM tokens',len(self.ids),flush=True)
    def end(self):pass
native_step=CustomTrainer.prediction_step
native_gen=DixtralForConditionalGeneration.generate
def step(self,model, inputs,*args,**kwargs):
    global tokenizer
    tokenizer=self.processing_class
    keys=[tokenizer.decode(s,skip_special_tokens=True) for s in inputs['idxs']]
    assert keys==['sdm_MTG_32069_sc_plaza_0-61,Beth']
    return native_step(self,model,inputs,*args,**kwargs)
def generate(self,*args,**kwargs):
    assert kwargs['input_features'].shape[0]==12 and kwargs['input_ids'].shape==(1,4508)
    assert not self.training and self.generation_config.max_new_tokens==96 and not self.generation_config.do_sample
    stream=Stream(kwargs['input_ids'],tokenizer)
    print('STREAM prefill',kwargs['input_features'].shape,flush=True)
    result=native_gen(self,*args,streamer=stream,**kwargs)
    assert result[0,kwargs['input_ids'].shape[1]:].tolist()==stream.ids
    (out/'returned.json').write_text(json.dumps({'tokens':len(stream.ids),'matches_returned_ids':True})+'\n')
    raise TargetComplete
CustomTrainer.prediction_step=step
DixtralForConditionalGeneration.generate=generate
sys.argv=sys.argv[1:]
try:runpy.run_path(sys.argv[0],run_name='__main__')
except TargetComplete:pass
else:raise RuntimeError('No target was captured')
