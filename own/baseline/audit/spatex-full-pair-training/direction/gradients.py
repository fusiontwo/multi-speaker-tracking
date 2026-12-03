"""Measure the native train-mode loss on the registered co-active windows."""
from common import *
import torch.nn.functional as F
import overlay

def norm(x):
    return float(torch.linalg.vector_norm(x.detach()))

def cosine(a,b):
    return float(F.cosine_similarity(a.flatten(),b.flatten(),dim=0,eps=1e-20))

def vector(grads):
    return torch.cat([x.detach().flatten() for x in grads])

def measure(m,b,image,cues,c,t,seed,component_grads):
    torch.manual_seed(seed)
    q=cues[c:c+1].clone().requires_grad_(True)
    logits=[]
    hook=m.activity_head.register_forward_hook(lambda _,a,z:logits.append(z))
    try:
        y,loss=m(b['mixture'],image[t:t+1],b['enrollment'],q,mic_mask=b['mic_mask'],mic_xyz=b['mic_xyz'])
    finally:
        hook.remove()
    z=logits[0]
    mask=b['mic_mask']
    gt=image[t:t+1]
    label=m._compute_oracle_activity(gt,mask,z.shape[-1])
    spatial=net.spatial_fidelity_losses(y,gt,mask,m.win,m.hop,
             smoothing_frames=m.coherence_smoothing_frames,energy_floor_db=m.spatial_energy_floor_db,
             eps=m.spatial_loss_eps)
    terms=dict(pcm=net.masked_pcm_loss(b['mixture'],y,gt,mask,m.win,m.hop),
               activity=m.act_loss_weight*F.binary_cross_entropy_with_logits(z,label),
               ipd=m.ipd_loss_weight*spatial['ipd_loss'],coherence=m.coherence_loss_weight*spatial['coherence_loss'])
    torch.testing.assert_close(sum(terms.values()),loss,atol=2e-7,rtol=2e-6)
    names,params=zip(*m.named_parameters())
    ai=[i for i,n in enumerate(names) if n.startswith('azim_embedding.')]
    ap=[params[i] for i in ai]
    # SI-SNR uses the same uncentered, channel-zero convention as Gate 3.
    w=y[0,0]
    def score(r):
        proj=torch.dot(w,r)/torch.dot(r,r)*r
        return 10*torch.log10(proj.square().sum()/(w-proj).square().sum())
    margin=score(image[t,0])-score(image[1-t,0])
    ranking_grad=torch.autograd.grad(margin,y,retain_graph=True)[0]
    parts={}
    contributions=[]
    wave_parts=[]
    for name,val in terms.items():
        d=torch.autograd.grad(val,y,allow_unused=True,retain_graph=True)[0]
        if d is not None:
            wave_parts.append(d.detach())
        parts[name]=dict(weighted_loss=float(val.detach()),wave_grad_norm=0 if d is None else norm(d),
                         descent_cos_requested_margin=None if d is None else cosine(-d,ranking_grad))
        if name=='activity':
            assert d is None and torch.autograd.grad(val,q,allow_unused=True,retain_graph=True)[0] is None
        if component_grads:
            if d is None:
                contribution=torch.zeros(sum(v.numel() for v in ap))
            else:
                contribution=vector(torch.autograd.grad(y,ap,grad_outputs=d.detach(),retain_graph=True))
            parts[name]['azimuth_param_grad_norm']=norm(contribution)
            contributions.append(contribution)
    total_wave=torch.autograd.grad(loss,y,retain_graph=True)[0]
    wave_residual=norm(sum(wave_parts)-total_wave)/max(norm(total_wave),1e-20)
    assert wave_residual<1e-5,wave_residual
    chained=None
    if component_grads:
        chained=vector(torch.autograd.grad(y,ap,grad_outputs=total_wave.detach(),retain_graph=True))
    gq,*g=torch.autograd.grad(loss,[q,*params],allow_unused=True)
    selected=vector([g[i] for i in ai])
    if component_grads:
        residual=norm(sum(contributions)-selected)/max(norm(selected),1e-20)
        chain_residual=norm(chained-selected)/max(norm(selected),1e-20)
        assert torch.isfinite(sum(contributions)).all()
    else:
        residual=chain_residual=None
    groups={}
    for prefix in ('encoder.','encoder_tac.','activity_head.','spk_encoder.','mix_blocks.','block_tacs.','decoder.',
                   *(f'azim_embedding.{i}.' for i in range(6))):
        picked=[v for k,v in zip(names,g) if k.startswith(prefix) and v is not None]
        groups[prefix]=sum(norm(x)**2 for x in picked)**0.5
    assert all(v>0 for v in groups.values())
    all_grad=vector([torch.zeros_like(p) if v is None else v for p,v in zip(params,g)])
    assert torch.isfinite(all_grad).all() and norm(gq)>0
    result=dict(cue=c,reference=t,loss=float(loss.detach()),terms=parts,grad_norm=norm(all_grad),azimuth_grad_norm=norm(selected),
                cue_grad_norm=norm(gq),group_grad_norm=groups,activity_positive=int(label.sum()),activity_frames=label.numel(),
                activity_target_hash=tensor_hash(label),activity_logits_hash=tensor_hash(z),wave_hash=tensor_hash(y),
                requested_margin_db=float(margin.detach()),total_descent_cos_requested_margin=cosine(-total_wave,ranking_grad),
                component_gradient_relative_residual=residual,wave_gradient_relative_residual=wave_residual,
                native_wave_vjp_relative_residual=chain_residual)
    return result,all_grad,selected

def main():
    overlay.apply_block_checkpointing()
    crops=read(ROOT/'audit/spatex-paired-12step-cpu/scenes.json')['scenes']
    results=[]
    for name in ('release85','hold3'):
        m=model(name).train()
        initial={k:v.detach().clone() for k,v in m.state_dict().items()}
        for split,key in [('gate','known'),('validation','heldout')]:
            s=scene(split,0)
            crop=crops[key][0]
            lo=crop['crop_start']
            cut=slice(lo,lo+2048)
            b=dict(s['batch'],mixture=s['batch']['mixture'][...,cut].contiguous())
            image=s['images'][...,cut].contiguous()
            assert tensor_hash(b['mixture'])==crop['crop_sha256']
            records=[]
            matched=[]
            for c,t in [(0,0),(0,1),(1,0),(1,1)]:
                m.load_state_dict(initial)
                r,g,a=measure(m,b,image,s['cues'],c,t,8000,c==t)
                records.append(r)
                if c==t:
                    matched.append((g,a))
                del g,a
            assert records[0]['wave_hash']==records[1]['wave_hash'] and records[2]['wave_hash']==records[3]['wave_hash']
            assert len({r['activity_logits_hash'] for r in records})==1
            results.append(dict(label=name,split=split,i=0,crop_start=lo,crop_sha=crop['crop_sha256'],seed=8000,rows=records,
                                paired_gradient_cos_all=cosine(matched[0][0],matched[1][0]),
                                paired_gradient_cos_azimuth=cosine(matched[0][1],matched[1][1])))
            print(name,split,[round(r['loss'],4) for r in records],flush=True)
    finish('gradients.json',dict(scene_checkpoints=results,training_forwards=16,updates=0))
if __name__=='__main__':
    main()
