"""Check inactive adaptation branches separately from the scored model, and PATSE's channel-axis math."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from evaluation.io import digest,load_audio,read_jsonl


def patse():
    from baselines.patse.supervised_inference import load_supervised
    net,_=load_supervised('results/metrics/four_model_validation/patse/rooms_77.pt','cpu')
    m=net.mcff.double()
    x=torch.randn(1,4,3,5,net.feature_dim,dtype=torch.float64,requires_grad=True)
    def stage(layer,z):
        conv,act=layer
        return F.prelu(F.conv2d(z,conv.weight,conv.bias,padding=conv.padding),act.weight)
    channels=[x[:,i].permute(0,3,1,2) for i in range(4)]
    transformed=[stage(m.transform[2:],stage(m.transform[:2],v)) for v in channels]
    global_feature=sum(transformed)/len(channels)
    ref=(sum(v+stage(m.fusion,torch.cat((v,global_feature),dim=1)) for v in channels)/len(channels)).permute(0,2,3,1)
    actual=m(x)
    dref=torch.autograd.grad(ref.square().mean(),(x,*m.parameters()))
    dact=torch.autograd.grad(actual.square().mean(),(x,*m.parameters()))
    loss=float((ref-actual).abs().max().detach())
    grad=max(float((a-b).abs().max()) for a,b in zip(dref,dact,strict=True))
    assert loss<1e-12 and grad<1e-12
    return dict(aggregation_max_abs=loss,all_mcff_gradient_max_abs=grad)


def auxiliary():
    from baselines.mca_dcf_ds.channel_fusion import fuse
    from baselines.mca_dcf_ds.official_spatial import spatial_window
    from baselines.mca_dcf_ds.upstream import load_predecessor_nsd
    m=Path('results/metrics')
    root=m/'mca_five_epoch_local_teacher/dev/000'
    source=m/'nsd_full_cohort/dev/000/nsd'
    ck=root/'adapted/latest.pt'
    old=m/'baseline_qualification/mca_spatial_repair/selected.pt'
    route=json.loads((root/'complete.json').read_text())
    assert digest(ck)==route['adapted_model_sha256'] and digest(old)!=digest(ck)
    z=np.load(source/'windows.npz')
    features=[torch.from_numpy(z[k][:1]).cuda().float() for k in ['fbank','ivectors','initial_activity']]
    net,_=load_predecessor_nsd(ck)
    with torch.no_grad():
        logits=net.eval()(*features).cpu().numpy()
    archived=np.load(root/'probabilities.npz')['logits']
    parent=np.load(source/'probabilities.npz')['logits']
    assert np.allclose(logits,archived[:1],atol=1e-5)
    gate=np.load(m/'adaptation_full_cohort/dev/000/priors.npz')
    clean=(gate['spatial_probability']>.2)&~((gate['nsd_probability']>.5).sum(0)>1)&gate['nsd_supported']
    assert np.array_equal(clean,gate['clean_activity'])
    folder=m/'notsofar_channel_fusion/dev/MTG_30860/mc_plaza_0'
    arrays=[np.load(folder/f'ch{i}/posterior.npz')['probabilities'] for i in range(7)]
    speakers=list(range(arrays[0].shape[0]))
    clock=np.arange(arrays[0].shape[1]+1)/100
    rows=[dict(channel=i,speakers=speakers,boundaries_seconds=clock,speaker_coverage=np.ones_like(p),activity=p) for i,p in enumerate(arrays)]
    a=fuse(rows)
    error=float(np.max(abs(a-sum(p.astype('float64') for p in arrays)/7)))
    assert error<1e-12
    session=next(s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['session']=='MTG_32000')
    rec=next(r for r in session['recordings'] if r['recording']=='mc_plaza_0')
    audio,sr=load_audio(rec,20,28)
    turns=json.loads((old.parent/'MTG_32000/activity.json').read_text())
    t=20+np.arange(len(audio))/sr
    labels=np.array([np.logical_or.reduce([(t>=u['start'])&(t<u['end']) for u in turns if u['speaker']==spk]) for spk in sorted({u['speaker'] for u in turns})])
    post,info=spatial_window(audio,labels[labels.any(1)])
    simplex=float(np.abs(post.sum(0)-1).max())
    return dict(five_epoch_student=digest(ck),independent_local_teacher=route['teacher_sha256'],scored_mc=digest(old),
                first_window_adapted_logits_max_abs=float(abs(logits-archived[:1]).max()),
                adapted_vs_parent_logits_mean_abs=float(abs(archived-parent).mean()),adaptation_gate_cells=int(clean.size),
                channel_mean_max_abs=error,fused_vs_ch0_mean_abs=float(np.abs(a-arrays[0]).mean()),
                wpe_cacgmm=dict(session=session['session'],start=20,end=28,prior='estimated NSD',shape=list(post.shape),
                                normalization_max_abs=simplex,config=info['cACGMM']),
                scope='Separate component paths, absent from the scored MC checkpoint and its inference call.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    out=p.parse_args().output
    torch.set_num_threads(2);torch.manual_seed(87)
    out.write_text(json.dumps(dict(patse=patse(),mca=auxiliary()),indent=2)+'\n')
