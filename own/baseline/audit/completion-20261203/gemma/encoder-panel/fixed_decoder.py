"""Measure the restored E4B on the paired dev inputs used by the direction probes."""
import hashlib
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import counterfactual as data
from counterfactual_train import G, actual, install


def sha_tensor(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

def attention_visibility(kwargs, spatial):
    """Inspect the mask actually passed to self-attention on the final prefill query."""
    mask=kwargs['attention_mask']
    result=dict(positions_sha256=sha_tensor(kwargs['position_ids']))
    if mask is None:
        return dict(result,mask_type='implicit',visible_spatial=None)
    assert torch.is_tensor(mask) and mask.ndim==4 and mask.shape[0]==1
    assert mask.shape[-2]==spatial.shape[1] and mask.shape[-1]>=spatial.shape[1]
    keys=mask[0,:,-1,:spatial.shape[1]][:,spatial[0]]
    visible=keys if mask.dtype==torch.bool else keys==0
    return dict(result,mask_type=str(mask.dtype),shape=list(mask.shape),spatial_key_mask_sha256=sha_tensor(keys),
                visible_spatial=visible.sum(-1).tolist())


def main():
    read=lambda p:json.loads(p.read_bytes())
    pre=read(HERE/'fixed-question.json')
    source=read(HERE.parent/'kv/g3-training.json')
    cp=Path(source['checkpoint'])
    assert data.digest(cp)==source['sha256']==pre['adapter']
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    base,tok,fe,ids=G.load_backbone(str(actual.SNAP),'cpu',False)
    model=G.SpatialGemma3n(base,lora=True)
    lm=base.model.language_model
    install(lm)
    weights=torch.load(cp,mmap=True,map_location='cpu',weights_only=False)
    trainables={k:p for k,p in lm.named_parameters() if p.requires_grad}
    assert trainables.keys()==weights['lora'].keys()
    for p in trainables.values():p.data=p.data.float()
    lm.load_state_dict(weights['lora'],strict=False)
    model.proj.load_state_dict(weights['proj'])
    del weights
    base.eval()
    model.proj.eval()
    roster=read(HERE.parent/'counterfactual-roster.json')['groups']['val']['T2']
    source_hash=dict(read(HERE.parent/'counterfactual-inputs.json')['bundles'])
    folder=data.OUT/'t2-baseline-cpu'
    folder.mkdir(exist_ok=True)
    binding=dict(adapter=source['sha256'],code=data.digest(Path(__file__)),protocol=data.digest(HERE/'fixed-decoder.md'),
        model=actual.REV,kv=data.digest(HERE.parent/'kv/sharing.py'),max_tokens=24)
    data.seal(folder/'binding.json',binding)
    records=[]
    with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
        for row in roster:
            sid=row['id']
            path=data.OUT/(sid+'.json')
            assert data.digest(path)==source_hash[sid] and data.digest(path.with_suffix('.npz'))==read(path)['bundle']
            text=[G.encode_example(tok,ids,data.C.PROMPTS['T2']['system'],row['question'],a) for a in row['answers']]
            assert text[0][0]==text[1][0] and all(len(x[1])==2 and x[1][1]==ids['eot'] for x in text)
            p=torch.tensor([text[0][0]])
            spatial=p==G.SPATIAL_PH
            assert spatial.sum()==188
            answers=[torch.tensor([x[1]]) for x in text]
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as bundle:
                f,mask=G.features(fe,bundle['mono'])
                f=f.to(base.dtype)
                pair=[]
                for i,name,tag in ((0,'native','native'),(1,'rotated','rotated'),(0,'native','duplicate-native')):
                    out=folder/(sid+'-'+tag+'.json')
                    if not out.exists():
                        x=torch.tensor(bundle[name].astype('f4')).unsqueeze(0)
                        lls=[]
                        for a in answers:
                            seq=torch.cat([p,a],dim=1)
                            labels=seq.clone()
                            labels[:,:p.shape[1]]=-100
                            before=model.hook_calls
                            ll=-float(model.forward(seq,torch.ones_like(seq),f,mask,x,labels=labels).loss)
                            assert np.isfinite(ll) and model.hook_calls==before+1
                            lls.append(ll)
                        observed=[]
                        masks={}
                        def inspect(module,args,kwargs):
                            embeddings=kwargs['inputs_embeds']
                            if embeddings.shape[1]==p.shape[1]:
                                observed.append(dict(nonspatial=sha_tensor(embeddings[~spatial]),spatial=sha_tensor(embeddings[spatial])))
                        def inspect_attention(kind,module,args,kwargs):
                            if kwargs['hidden_states'].shape[1]==p.shape[1]:
                                assert kind not in masks
                                masks[kind]=attention_visibility(kwargs,spatial)
                        before=model.hook_calls
                        model._spatial=(spatial,model.proj(x).reshape(-1,base.config.text_config.hidden_size))
                        try:
                            with ExitStack() as hooks:
                                hooks.enter_context(lm.register_forward_pre_hook(inspect,with_kwargs=True))
                                for kind in ('full_attention','sliding_attention'):
                                    layer=next(v for v in lm.layers if v.attention_type==kind)
                                    hooks.enter_context(layer.self_attn.register_forward_pre_hook(partial(inspect_attention,kind),with_kwargs=True))
                                g=base.generate(input_ids=p,attention_mask=torch.ones_like(p),input_features=f,input_features_mask=mask,
                                    max_new_tokens=24,do_sample=False,eos_token_id=ids['eot'],pad_token_id=0,
                                    return_dict_in_generate=True,output_logits=True)
                        finally:
                            model._spatial=None
                        assert model.hook_calls==before+1 and len(observed)==1 and len(masks)==2
                        words=g.sequences[0,p.shape[1]:].tolist()
                        first={word:float(g.logits[0][0,a[0,0]]) for word,a in zip(row['answers'],answers)}
                        reply=tok.decode(words,skip_special_tokens=True)
                        data.seal(out,dict(binding=binding,id=sid,mode=tag,expected=row['answers'][i],ll=lls,first=first,tokens=words,
                            complete=bool(words and words[-1]==ids['eot']),reply=reply,embeddings=observed[0],attention=masks))
                    info=read(out)
                    assert info['binding']==binding and info['expected']==row['answers'][i]
                    pair.append(info)
            a,b,duplicate=pair
            for key in ('embeddings','attention','ll','first','tokens','reply','complete'):
                assert a[key]==duplicate[key], (sid,key)
            assert a['embeddings']['nonspatial']==b['embeddings']['nonspatial'] and a['embeddings']['spatial']!=b['embeddings']['spatial']
            assert a['attention']==b['attention']
            assert a['expected']!=b['expected']
            nominal_both=(duplicate['ll'][0]>duplicate['ll'][1] and a['ll'][1]>a['ll'][0])
            records.append(dict(id=sid,teacher=a['ll'][0]>a['ll'][1] and b['ll'][1]>b['ll'][0],
                greedy=all(v['complete'] and data.C.norm_text(v['reply'])==v['expected'] for v in (a,b)),
                duplicate_nominal_both=nominal_both,files=[str(folder/(sid+'-'+n+'.json')) for n in ('native','rotated','duplicate-native')]))
    assert len(records)==4
    data.seal(HERE/'fixed-decoder.json',dict(binding=binding,rows=records,
        teacher=sum(v['teacher'] for v in records),greedy=sum(v['greedy'] for v in records)))
if __name__=='__main__':
    main()
