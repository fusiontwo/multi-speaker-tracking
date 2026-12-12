"""Intervene on the actual Gemma decoder acoustic embeddings while holding the spatial prompt fixed."""
import json
import os
import tempfile
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from learn import G, GEM, OUT, CODE, actual, evaluate, install, sha, h, store, read


def main():
    endpoint=read(HERE/'result.json')
    cp=Path(endpoint['checkpoint'])
    assert sha(cp)==endpoint['sha256']
    design=sha(HERE/'modality-registration.md')
    binding=h(repr([design,sha(Path(__file__)),endpoint['sha256'],sha(CODE/'sharing.py'),
                    sha(CODE/'pllm_gemma3n.py'),sha(HERE/'learn.py'),sha(HERE/'upstream.json')]).encode())
    dest=HERE/'modality.json'
    if dest.exists():
        assert read(dest)['binding']==binding
        return
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model,tok,fe,ids=G.load_backbone(str(actual.SNAP),'cpu',False)
    spatial=G.SpatialGemma3n(model,lora=True)
    lm=model.model.language_model
    install(lm)
    weights=torch.load(cp,weights_only=False,map_location='cpu',mmap=True)
    trainables={k:p for k,p in lm.named_parameters() if p.requires_grad}
    assert weights['next_update']==8 and trainables.keys()==weights['lora'].keys()
    for param in [*trainables.values(),*spatial.proj.parameters()]:
        param.data=param.data.float()
    lm.load_state_dict(weights['lora'],strict=False)
    spatial.proj.load_state_dict(weights['proj'])
    del weights
    roster=read(HERE/'roster.json')
    control=read(HERE/'upstream.json')
    samples=[]
    token_ids={}
    for r in sorted(control['pairs']['val'],key=lambda r:r['id']):
        path=OUT/(r['id']+'.npz')
        assert sha(path)==r['bundle']
        with np.load(path,allow_pickle=False) as data:
            entry=dict(id=r['id'],acoustic=G.features(fe,data['mono']))
            for mode in ('native','rotated'):
                field=r['conditions'][mode]
                prompt,answer=G.encode_example(tok,ids,roster['system'],roster['question'],field['answer'])
                assert token_ids.setdefault(field['answer'],answer[0])==answer[0]
                assert h(data[mode].tobytes())==field['spatial_sha256']
                entry[mode]=dict(x=torch.from_numpy(data[mode].astype('f4')),answer=field['answer'],prompt=torch.tensor([prompt]))
        samples.append(entry)
    assert len(samples)==4 and len(token_ids)==2
    prompt=samples[0]['native']['prompt']
    assert all(torch.equal(s[m]['prompt'],prompt) for s in samples for m in ('native','rotated'))
    amask=prompt==model.config.audio_token_id
    smask=prompt==G.SPATIAL_PH
    assert amask.sum()==188 and smask.sum()==188 and not (smask&amask).any()
    native=endpoint['endpoint']['val']
    reports={}
    receipts=OUT/'modality-observations'
    receipts.mkdir(exist_ok=True)
    def observe(item, mode, zero):
        # evaluate() caches each generated item. Validate the stored hook observation for every cached result too.
        key=item['id']+'-'+mode
        meta=receipts/(key+'.json')
        persisted=read(meta) if meta.exists() else dict(binding=binding,observations=[])
        assert persisted['binding']==binding
        def hook(module,args,kwargs):
            embeds=kwargs['inputs_embeds']
            assert embeds.shape[:2]==prompt.shape and embeds.dtype==model.dtype
            before=embeds.detach()
            acoustic=before[amask]
            if zero:
                after=before.masked_fill(amask.unsqueeze(-1),0)
                assert torch.equal(before[~amask],after[~amask]) and after[amask].count_nonzero()==0
                kwargs['inputs_embeds']=after
            else:
                after=before
            def digest(value):
                return h(value.contiguous().view(torch.uint8).numpy().tobytes())
            obs=dict(original_audio=digest(acoustic),actual_audio=digest(after[amask]),
                     space=digest(after[smask]),rest=digest(after[~(smask|amask)]),acoustic_norm=float(acoustic.float().norm()))
            assert obs['acoustic_norm']>0
            if obs not in persisted['observations']:
                persisted['observations'].append(obs)
                with tempfile.NamedTemporaryFile(mode="w",dir=meta.parent,delete=False) as stream:
                    json.dump(persisted,stream,allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(stream.name,meta)
            return args,kwargs
        with lm.register_forward_pre_hook(hook,with_kwargs=True):
            result=evaluate('val','modality-'+mode,model,spatial,tok,ids,[item],token_ids,binding)
        if not meta.exists():
            raise RuntimeError('missing decoder observation for '+key)
        audit=read(meta)
        assert audit['binding']==binding
        return result['pairs'][0],audit['observations']
    for mode in ('identity','crossed','spatial-only'):
        rows=[]
        all_observations=[]
        for i,item in enumerate(samples[:1] if mode=='identity' else samples):
            acoustic=samples[(i+1)%4]['acoustic'] if mode=='crossed' else item['acoustic']
            entry=dict(item,acoustic=acoustic)
            row,obs=observe(entry,mode,mode=='spatial-only')
            if mode=='identity':
                previous=next(r for r in native['pairs'] if r['id']==item['id'])
                for name,v in row['outputs'].items():
                    assert all(v[k]==previous['outputs'][name][k] for k in ('yes_logit','no_logit','greedy_token_id','projected_sha256'))
            rows.append(row)
            all_observations.append(obs)
        metrics=[]
        for row in rows:
            sides=[row['outputs'][k+'_physical'] for k in ('native','rotated')]
            margins={s['expected']:s['yes_logit']-s['no_logit'] for s in sides}
            metrics.append(dict(scene=row['id'],common=(margins['yes']+margins['no'])/2,
                signed_rotation_effect=(margins['yes']-margins['no'])/2,paired_choice=all(s['first']==s['expected'] for s in sides),
                paired_rank=margins['yes']>0>margins['no'],space_zero_pair=row['zero']['first']))
        assert not any(v['space_zero_pair'] for v in metrics)
        reports[mode]=dict(metrics=metrics,pairs=rows,observations=all_observations)
    def observed_for(arm, index, field):
        return {o[field] for o in reports[arm]['observations'][index]}
    for i in range(len(samples)):
        actual_cross=observed_for('crossed',i,'actual_audio')
        assert actual_cross==observed_for('spatial-only',(i+1)%len(samples),'original_audio')
        assert len(actual_cross)==1 and actual_cross!=observed_for('spatial-only',i,'original_audio')
        assert all(observed_for('crossed',i,k)==observed_for('spatial-only',i,k) for k in ('space','rest'))
    assert observed_for('identity',0,'actual_audio')==observed_for('spatial-only',0,'original_audio')
    # Teacher forcing at the prompt boundary uses exactly the same sequence prefix as greedy step one.
    item=samples[0]
    v=item['native']
    model.eval()
    with torch.inference_mode():
        f,m=item['acoustic']
        y=spatial.forward(prompt,torch.ones_like(prompt),f.to(model.dtype),m,v['x'][None]).logits[0,-1].float()
    gold=native['pairs'][next(i for i,p in enumerate(native['pairs']) if p['id']==item['id'])]['outputs']['native_physical']
    teacher={name:float(y[t]) for name,t in token_ids.items()}
    assert int(y.argmax())==gold['greedy_token_id']
    discrepancy=max(abs(teacher[k]-gold[k+'_logit']) for k in teacher)
    store(dest,dict(binding=binding,conditions=reports,teacher_on_identity=teacher,max_teacher_greedy_logit_delta=discrepancy,
                    teacher_argmax_identical=True,official_cells=0))
    print({name:sum(m['paired_rank'] and m['paired_choice'] for m in value['metrics']) for name,value in reports.items()})

if __name__=='__main__':
    main()
