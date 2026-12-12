"""Exercise cached, uncached and checkpointed training with actual audio and spatial inputs."""
import hashlib
import json
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import real_gates as r
sys.path.insert(0,str(HERE))
from sharing import install

def main():
    import torch
    import pllm_gemma3n_licensed as G
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(20261202)
    g1=json.loads((HERE.parent/'g1.json').read_bytes())
    assert len(json.loads((HERE/'layers.json').read_bytes()))==2
    base,tok,fe,ids=G.load_backbone(str(r.SNAP),'cpu',False)
    wrapper=G.SpatialGemma3n(base,lora=True)
    base.eval()
    wrapper.proj.eval()
    assert not any(m.training for m in base.modules())
    lm=base.model.language_model
    params={k:p for k,p in lm.named_parameters() if p.requires_grad}
    for p in params.values():p.data=p.data.float()
    store=G.Store('train')
    sid=g1['training_scene']
    mono=store.dry_mono(sid)
    spatial=store.spatial(sid)[None]
    assert hashlib.sha256(mono.tobytes()).hexdigest()==g1['mono_sha256']
    assert hashlib.sha256(spatial.numpy().tobytes()).hexdigest()==g1['spatial_sha256']
    f,fmask=G.features(fe,mono)
    prompt,answer=g1['prompt_ids'],g1['answer_ids']
    x=torch.tensor([prompt+answer])
    label=x.clone();label[:,:len(prompt)]=-100
    selected=torch.arange(len(prompt)-1,x.shape[1]-1)
    def forward(cache,target=None,zero=False):
        with torch.autocast('cpu',dtype=torch.bfloat16):
            projected=wrapper.proj(spatial).flatten(0,1)
            wrapper._spatial=(x==G.SPATIAL_PH,torch.zeros_like(projected) if zero else projected)
            try:
                kw={'logits_to_keep':selected} if target is None else {'labels':target}
                calls=wrapper.hook_calls
                result=base(input_ids=x,attention_mask=torch.ones_like(x),position_ids=torch.arange(x.shape[1])[None],
                            input_features=f.bfloat16(),input_features_mask=fmask,use_cache=cache,**kw)
                assert wrapper.hook_calls==calls+1
                return result
            finally:
                wrapper._spatial=None
    def logits(cache,zero=False):
        return forward(cache,zero=zero).logits[0].float().clone()
    def diff(a,b):
        delta=(a-b).abs()
        return dict(max=delta.max().item(),rms=delta.square().mean().sqrt().item(),
                    greedy_equal=int((a.argmax(-1)==b.argmax(-1)).sum()))
    with torch.inference_mode():
        old_uncached=logits(False)
        old_cached=logits(True)
        old_difference=diff(old_uncached,old_cached)
        del old_uncached
        bank=install(lm)
        fixed=logits(False)
        fixed_cached=logits(True)
        original_cache=diff(fixed,old_cached)
        del old_cached
        comparison=diff(fixed,fixed_cached); del fixed_cached
        repeat=diff(fixed,logits(False))
        zero=diff(fixed,logits(False,zero=True))
        assert old_difference['max']>0 and zero['max']>0
        assert comparison['max']<=max(.125,2*repeat['max']) and comparison['greedy_equal']==len(answer)
        assert original_cache['max']<=max(.125,2*repeat['max']) and original_cache['greedy_equal']==len(answer)
        del fixed
    pairs={a.layer_idx:a.kv_shared_layer_index for layer in lm.layers if (a:=layer.self_attn).is_kv_shared_layer}
    assert len(pairs)==15 and set(bank)==set(pairs.values())=={18,19}
    lm.train();wrapper.proj.train()
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    loss=forward(False,target=label).loss
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in params.values() if p.grad is not None)
    grads={k:float(p.grad.norm()) if p.grad is not None else None for k,p in params.items()}
    pg={k:float(p.grad.norm()) for k,p in wrapper.proj.named_parameters()}
    for i in pairs:
        for part in ('q_proj','k_proj','v_proj','o_proj'):
            val=grads[f'layers.{i}.self_attn.{part}.lora_B.default.weight']
            if part in ('k_proj','v_proj'):assert val is None or val==0
            else:assert val and val>0
    assert all(p.grad is None for p in base.parameters() if not p.requires_grad)
    assert all(v>0 for v in pg.values())
    r.save('kv/g2.json',dict(status='PASS',base_revision=r.REV,old_g1_sha256=r.digest(HERE.parent/'g1.json'),
       implementation_sha256=r.digest(HERE/'sharing.py'),layer_control_sha256=r.digest(HERE/'layers.json'),
       donors=pairs,answer_tokens=len(answer),scene=sid,old_uncached_vs_native_cached=old_difference,
       corrected_uncached_vs_native_cached=original_cache,corrected_uncached_vs_corrected_cached=comparison,
       repeat=repeat,zero_spatial=zero,loss=loss.item(),lora_gradients=grads,projector_gradients=pg,frozen_with_grad=0))
if __name__=='__main__':
    main()
