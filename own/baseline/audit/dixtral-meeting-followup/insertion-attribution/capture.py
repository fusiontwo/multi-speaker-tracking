"""Observe true generated continuations before any scoring or release cleanup."""
import hashlib,json,os,runpy,sys,time
from pathlib import Path
import numpy as np
import torch
from lhotse import CutSet
import train
from models.dixtral.modeling_dixtral import DixtralForConditionalGeneration
from utils.evaluation import process_session
from utils.trainers import CustomTrainer
out=Path(os.environ['EXPERIMENT_PATH'])
items=json.loads((out/'items.json').read_bytes())
cuts={}
for name in items:
    cut,=CutSet.from_file(out/(name+'.jsonl.gz'))
    cuts[cut.id]=(name,cut)
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
assert not torch.cuda.is_available()
orig_step=CustomTrainer.prediction_step
orig_gen=DixtralForConditionalGeneration.generate
context={}
def step(self,model,inputs,*args,**kwargs):
    tok=self.processing_class
    context.update(tok=tok,keys=[tok.decode(r,skip_special_tokens=True).split(',') for r in inputs['idxs']])
    return orig_step(self,model,inputs,*args,**kwargs)
def generate(self,*args,**kwargs):
    tok,keys=context['tok'],context['keys']
    assert not self.training and next(self.parameters()).device.type=='cpu' and not self.generation_config.do_sample
    assert self.generation_config.max_new_tokens==192 and self.generation_config.num_beams==1
    p=kwargs['input_ids']
    print('TRACE start',keys,'prompt shape',p.shape,flush=True)
    start=time.monotonic()
    seq=orig_gen(self,*args,**kwargs)
    assert torch.equal(seq[:,:p.shape[1]],p)
    for (cid,spk),ids,prompt in zip(keys,seq.tolist(),p.tolist(),strict=True):
        name,cut=cuts[cid]
        cont=ids[len(prompt):]
        eos=tok.eos_token_id in cont
        if eos: cont=cont[:cont.index(tok.eos_token_id)+1]
        native,=process_session(np.array(ids),tok,spk,cut)
        record=dict(cut=cid,speaker=spk,prompt_ids=prompt,all_token_ids=ids,new_ids=cont,eos=eos,
                    raw=tok.decode(cont,skip_special_tokens=True),with_prompt=tok.decode(ids,skip_special_tokens=True),
                    release=native['text'],generation_seconds_batch=time.monotonic()-start)
        with (out/(name+'-raw.jsonl')).open('a') as f: f.write(json.dumps(record)+'\n')
    print('TRACE captured',keys,flush=True)
    return seq
def metrics(pred,trainer,output_dir,text_norm,metrics_list=None,dataset=None,save_visualizations=True):
    cut,=dataset.cset
    name,_=cuts[cut.id]
    rows=[json.loads(l) for l in (out/(name+'-raw.jsonl')).read_text().splitlines()]
    assert [r['speaker'] for r in rows]==items[name]['speakers']
    tok=trainer.processing_class
    for r, labels, prediction in zip(rows,pred.label_ids,pred.predictions,strict=True):
        assert tok.decode(np.where(labels==-100,tok.pad_token_id,labels),skip_special_tokens=True)==cut.id+','+r['speaker']
        observed,=process_session(prediction.copy(),tok,r['speaker'],cut)
        assert observed['text']==r['release']
    return {}
CustomTrainer.prediction_step=step
DixtralForConditionalGeneration.generate=generate
train.compute_longform_metrics=metrics
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
