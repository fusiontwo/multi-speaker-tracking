"""Read the trained E4B's first differing physical answer token on the complete G3 panel."""
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from real_gates import OUT, SNAP, digest
from g3_eval import sha_tensor


def read(path):
    return json.loads(path.read_bytes())


def main(output):
    import numpy as np
    import torch
    import pllm_gemma3n_licensed as G
    import pllm_gemma_run as R
    sys.path.insert(0,str(HERE/'kv'))
    from sharing import install
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    verdict=read(HERE/'g3-verdict.json')
    if verdict['all_eight_expected_changes']:
        return
    binding=read(HERE/'kv/g3-training.json')
    checkpoint=Path(binding['checkpoint'])
    assert digest(checkpoint)==binding['sha256'] and binding['done']
    base,tok,fe,tids=G.load_backbone(str(SNAP),'cpu',False)
    S=G.SpatialGemma3n(base,lora=True)
    install(base.model.language_model)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    params={k:p for k,p in base.model.language_model.named_parameters() if p.requires_grad}
    assert params.keys()==state['lora'].keys() and state['revision']==binding['checkpoint'].split('/gemma-runs/')[1].split('/')[0]
    for name,param in params.items():
        param.data=state['lora'][name].detach().float()
    S.proj.load_state_dict(state['proj'],strict=True)
    del state
    base.eval()
    S.proj.eval()
    roster=read(HERE/'g3-roster.json')['heldout']
    scenes,_=R.cases(OUT,'test','sft')
    store=G.RotationStore('test',{s:scenes[s] for items in roster.values() for s,_ in items})
    rotated=copy.copy(store)
    rotated.E=np.load(OUT/'controls/emb-test-rot90.npy',mmap_mode='r')
    rotated.index=read(OUT/'controls/index-test-rot90.json')
    output.mkdir(exist_ok=True)
    cases=[]
    for task,items in roster.items():
        modes=('sft','query') if task=='T4' else ('rotation_reference','rotation_plus90')
        for sid,qi in items:
            rows=[read(HERE/'g3-predictions'/f'{mode}-{sid}-{qi}.json') for mode in modes]
            mono=store.eval_mono(sid)
            f,mask=G.features(fe,mono)
            assert all(hashlib.sha256(mono.tobytes()).hexdigest()==r['mono_sha256'] for r in rows)
            encoded=[G.encode_example(tok,tids,G.C.PROMPTS[task]['system'],r['user'],r['reference']) for r in rows]
            prompts,answers=zip(*encoded,strict=True)
            index=next(i for i,(a,b) in enumerate(zip(*answers)) if a!=b)
            prefix=answers[0][:index]
            ids=[a[index] for a in answers]
            test=[]
            for mode,row,prompt in zip(modes,rows,prompts,strict=True):
                assert row['adapter_sha256']==binding['sha256'] and row['kv_implementation_sha256']==digest(HERE/'kv/sharing.py')
                assert hashlib.sha256(np.asarray(prompt,dtype='<i8').tobytes()).hexdigest()==row['prompt_sha256']
                raw=(rotated if mode=='rotation_plus90' else store).spatial(sid)
                with torch.inference_mode():
                    projected=S.proj(raw[None]).flatten(0,1)
                assert sha_tensor(projected)==row['projected_sha256']
                def observe(proj,suffix):
                    with torch.inference_mode():
                        x=torch.tensor([prompt+suffix])
                        before=S.hook_calls
                        S._spatial=(x==G.SPATIAL_PH,proj)
                        try:
                            logits=base(input_ids=x,attention_mask=torch.ones_like(x),input_features=f.to(base.dtype),
                                input_features_mask=mask,use_cache=True,logits_to_keep=1).logits[0,-1].float()
                        finally:
                            S._spatial=None
                        assert S.hook_calls==before+1 and bool(torch.isfinite(logits).all())
                        return dict(first=int(logits.argmax()),reference_logits=logits[ids].tolist())
                prompt_control=observe(projected,[])
                assert prompt_control['first']==row['generated_token_ids'][0],(task,sid,mode)
                full=observe(projected,prefix) if prefix else prompt_control
                zero=observe(torch.zeros_like(projected),prefix)
                test.append(dict(mode=mode,greedy_positive_control=prompt_control['first'],full=full,zero=zero))
            if task!='T4':
                assert prompts[0]==prompts[1] and test[0]['zero']==test[1]['zero']
            def correct(key):
                a,b=[v[key]['reference_logits'] for v in test]
                return a[0]>a[1] and b[1]>b[0]
            result=dict(task=task,scene=sid,qa=qi,index=index,reference_token_ids=ids,
                tokens=[tok.decode([i]) for i in ids],cases=test,full_own_preference_on_both=correct('full'),
                zero_own_preference_on_both=correct('zero'))
            (output/f'{task}-{sid}-{qi}.json').write_text(json.dumps(result,indent=1)+'\n')
            cases.append(result)
    assert len(cases)==8
    (output/'summary.json').write_text(json.dumps(dict(cases=cases,adapter_sha256=binding['sha256'],
        free_generation_verdict_sha256=digest(HERE/'g3-verdict.json'),design_sha256=digest(HERE/'first-token-design.md'),
        code_sha256=digest(Path(__file__)),correct_under_both=sum(v['full_own_preference_on_both'] for v in cases),
        zero_correct_under_both=sum(v['zero_own_preference_on_both'] for v in cases)),indent=1)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
