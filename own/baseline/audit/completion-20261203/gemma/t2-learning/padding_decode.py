"""Cross recorded real and silent-window spatial tokens in the signed step-13 T2 decoder."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def hybrid(body,tail,k):
    import numpy as np
    assert body.shape==tail.shape==(188,256) and body.dtype==tail.dtype and 0<k<188
    assert tail[k:].tobytes()==tail[-1:].tobytes()*(188-k)
    result=np.concatenate((body[:k],tail[k:]))
    assert result[:k].tobytes()==body[:k].tobytes() and result[k:].tobytes()==tail[k:].tobytes()
    return result


def margins(rows):
    m={key:r['yes_logit']-r['no_logit'] for key,r in rows.items()}
    alternatives=[('native/native','native/rotated'),('rotated/rotated','rotated/native')]
    t=sum(rows[x]['greedy_token_id']!=rows[y]['greedy_token_id'] for x,y in alternatives)
    # Coordinates name prefix waveform/geometry then suffix silent geometry.
    a,b,c,d=(m[k] for k in ('native/native','native/rotated','rotated/native','rotated/rotated'))
    return dict(margins=m,body_effect=(a+b-c-d)/2,padding_effect=(a+c-b-d)/2,
                interaction=(a-b-c+d)/2,greedy_changes_at_fixed_body=t,
                changed_strict_binary_preference=sum((m[x]>0>m[y] or m[x]<0<m[y]) for x,y in alternatives))


def main():
    import numpy as np
    import torch
    sys.path.insert(0,str(HERE))
    from learn import CODE,G,OUT,actual,install,store

    endpoint=read(HERE/'result.json')
    archive=read(HERE/'upstream.json')
    groups=read(HERE/'padding.json')
    roster=read(HERE/'roster.json')
    assert sha(HERE/'upstream.json')==groups['upstream_sha256'] and sha(HERE/'roster.json')==archive['roster_sha256']
    cp=Path(endpoint['checkpoint'])
    checkpoint_digest=sha(cp)
    assert checkpoint_digest==endpoint['sha256']
    inputs=sorted((name,sha(path)) for name,path in [('design',HERE/'padding-registration.md'),
            ('endpoint',HERE/'result.json'),('code',Path(__file__)),('upstream',HERE/'upstream.json'),
            ('kv',CODE/'sharing.py'),('model',CODE/'pllm_gemma3n.py'),('learn',HERE/'learn.py'),('padding',HERE/'padding.json')])
    inputs.append(('adapter',checkpoint_digest))
    binding=hashlib.sha256(json.dumps(sorted(inputs)).encode()).hexdigest()
    dest=HERE/'padding-decoder.json'
    base=OUT/'padding-observations'
    if dest.exists():
        complete=read(dest)
        assert complete['binding']==binding and all(sha(base/k)==v for k,v in complete['sources'].items())
        return
    base.mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    model,tok,fe,ids=G.load_backbone(str(actual.SNAP),'cpu',False)
    spatial=G.SpatialGemma3n(model,lora=True)
    language=model.model.language_model
    install(language)
    weights=torch.load(cp,weights_only=False,map_location='cpu',mmap=True)
    trainables={k:p for k,p in language.named_parameters() if p.requires_grad}
    assert weights['next_update']==8 and trainables.keys()==weights['lora'].keys()
    for p in [*trainables.values(),*spatial.proj.parameters()]:
        p.data=p.data.float()
    language.load_state_dict(weights['lora'],strict=False)
    spatial.proj.load_state_dict(weights['proj'],strict=True)
    del weights
    model.eval();spatial.proj.eval()
    reports={}
    sources={}
    cases={r['id']:r for r in endpoint['endpoint']['val']['pairs']}
    geometry={r['id']:r for r in archive['pairs']['val']}
    indices={r['id']:r['K'] for r in groups['rows']['val']}
    assert cases.keys()==geometry.keys()==indices.keys() and len(cases)==4
    for idx,uid in enumerate(sorted(cases)):
        pair=cases[uid]
        upstream=geometry[uid]
        path=OUT/(uid+'.npz')
        assert sha(path)==upstream['bundle']
        with np.load(path,allow_pickle=False) as bundle:
            x={m:bundle[m] for m in ('native','rotated')}
            audio,mask=G.features(fe,bundle['mono'])
        assert all(hashlib.sha256(v.tobytes()).hexdigest()==upstream['conditions'][m]['spatial_sha256'] for m,v in x.items())
        prompt=None
        token_id={}
        for m,data in upstream['conditions'].items():
            raw,answer=G.encode_example(tok,ids,roster['system'],roster['question'],data['answer'])
            if prompt is None:
                prompt=torch.tensor([raw])
            assert torch.equal(prompt,torch.tensor([raw]))
            token_id[data['answer']]=answer[0]
        assert set(token_id)=={'yes','no'}
        rows={}
        for m,n in [('native','native'),('rotated','rotated'),('native','rotated'),('rotated','native')]:
            key=m+'/'+n
            if m==n and idx:
                rows[key]=pair['outputs'][m+'_physical']
                continue
            data=hybrid(x[m],x[n],indices[uid])
            observed=base/(uid+'-'+m+'-'+n+'.json')
            expected_hash=hashlib.sha256(data.tobytes()).hexdigest()
            if observed.exists():
                row=read(observed)
                assert (row['binding'],row['input'],row['uid'],row['body'],row['tail'])==(binding,expected_hash,uid,m,n)
            else:
                with torch.inference_mode():
                    proj=spatial.proj(torch.from_numpy(data.astype('f4'))[None]).flatten(0,1)
                    assert int((prompt==G.SPATIAL_PH).sum())==len(proj)==188
                    observed_spatial=[]
                    def observe(module,args,kwargs):
                        live=kwargs['inputs_embeds'][prompt==G.SPATIAL_PH]
                        assert torch.equal(live,proj.to(live.dtype))
                        observed_spatial.append(hashlib.sha256(live.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
                    spatial._spatial=(prompt==G.SPATIAL_PH,proj)
                    try:
                        with language.register_forward_pre_hook(observe,with_kwargs=True):
                            gen=model.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),input_features=audio.to(model.dtype),
                                input_features_mask=mask,max_new_tokens=1,do_sample=False,eos_token_id=ids['eot'],pad_token_id=0,
                                return_dict_in_generate=True,output_logits=True)
                    finally:
                        spatial._spatial=None
                    assert len(observed_spatial)==len(gen.logits)==1
                    vals=gen.logits[0][0].float()
                    row=dict(binding=binding,input=expected_hash,uid=uid,body=m,tail=n,greedy_token_id=int(gen.sequences[0,-1]),
                        yes_logit=float(vals[token_id['yes']]),no_logit=float(vals[token_id['no']]),
                        projected_sha256=hashlib.sha256(proj.numpy().tobytes()).hexdigest(),decoder_spatial_sha256=observed_spatial[0])
                store(observed,row)
            if m==n:
                baseline=pair['outputs'][m+'_physical']
                assert all(row[f]==baseline[f] for f in ('yes_logit','no_logit','greedy_token_id','projected_sha256'))
            sources[observed.name]=sha(observed)
            rows[key]=row
        reports[uid]=dict(rows=rows,expected={m:v['answer'] for m,v in upstream['conditions'].items()},effects=margins(rows))
    assert len(sources)==10
    store(dest,dict(binding=binding,sources=sources,results=reports,model_updates=0,official_cells=0))


if __name__=='__main__':
    main()
