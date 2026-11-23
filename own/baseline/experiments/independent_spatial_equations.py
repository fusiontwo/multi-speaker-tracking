"""Cross-check the shared predecessor blocks and the geometry/sign conventions."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from experiments.independent_paths import AUDIT
import json
import numpy as np
import torch
from baselines.mca_dcf_ds.repair_spatial_transfer import load_selected
from baselines.patse.components import pair_features,activity_aware_loss
from baselines.patse.model import phases_from_geometry
from baselines.patse.supervised_inference import load_supervised
from baselines.patse.tiger_backbone import load_backbone
from evaluation.io import digest

def check_mca():
    model,_=load_selected()
    independent=deepcopy(model.network)
    rng=np.random.default_rng(118)
    phase=rng.uniform(-np.pi,np.pi,(1,7,24,513))
    mag=rng.uniform(.01,.9,phase.shape)
    x=np.array(mag*np.exp(1j*phase),dtype=np.complex64)
    y=rng.uniform(size=(1,4,24)).astype('float32')
    z=torch.tensor(x,device='cuda'); hints=torch.tensor(y,device='cuda')
    # Independent Eq.6 from phases. Reference magnitude is normalized across time.
    phi=np.angle(x[:,1:])-np.angle(x[:,:1])
    ipd=np.arctan2(np.sin(phi),np.cos(phi))
    mag=np.abs(x[:,:1])
    norm=(mag-mag.mean(2,keepdims=True))/(mag.std(2,ddof=1,keepdims=True)+np.finfo(np.float32).eps)
    features=np.concatenate((np.broadcast_to(y[...,None],(1,4,24,513)),norm,ipd),axis=1).transpose(0,1,3,2).reshape(1,-1,24)
    taps=[{},{}]
    handles=[]
    for net,store in zip((model.network,independent),taps):
        for name,layer in net.named_modules():
            if name in ('conformer','linear','conformer.embed') or name.startswith('conformer.encoders.') and name.count('.')==2:
                def capture(_,args,value,key=name,store=store):
                    t=value[0] if isinstance(value,(tuple,list)) else value
                    store[key]=t.detach()
                handles.append(layer.register_forward_hook(capture))
    with torch.inference_mode():
        actual=model(z,hints)
        rows=independent(torch.tensor(features.copy(),device='cuda'))
    for h in handles:h.remove()
    compare={key:float((value-taps[1][key]).abs().max()) for key,value in taps[0].items()}
    compare['speech']=float((actual['speech_masks']-torch.stack(rows[:4],1)).abs().max())
    compare['noise']=float((actual['noise_mask']-rows[4]).abs().max())
    assert max(compare['speech'],compare['noise'])<1e-4 and len(compare)>=3
    return compare

def check_patse():
    ck=Path('results/metrics/four_model_validation/patse/rooms_77.pt')
    model,_=load_supervised(ck,'cpu')
    original,_=load_backbone('checkpoints/tiger')
    original.separator.load_state_dict(model.separator.state_dict(),strict=True)
    x=torch.randn(1,len(model.bands),model.feature_dim,32)
    with torch.inference_mode():
        delta=float((original.separator(x)-model.separator(x)).abs().max())
    xyz=torch.tensor([[[.01,.03,0],[.03,.04,.01],[-.05,.02,.01],[-.02,-.03,.02]]],dtype=torch.float64)
    u=torch.tensor([[.6,.8,0.]],dtype=xyz.dtype)
    freq=torch.arange(1,30,dtype=xyz.dtype)*250
    target=phases_from_geometry(xyz,u,freq,343.)
    phase=(xyz@u[:,:,None]).squeeze(-1)[...,None]*freq[None,None,:]*2*np.pi/343
    spectra=torch.exp(1j*phase)[...,None]
    f=pair_features(spectra,target)
    allpairs=list(combinations(range(4),2))
    expected=torch.stack([phase[:,i]-phase[:,j] for i,j in allpairs],dim=1)
    err=float((target-expected).abs().max())
    align=float((f[...,3]-1).abs().max())
    est=torch.randn(64,dtype=torch.float64,requires_grad=True);ref=torch.randn(64,dtype=est.dtype)
    silent=torch.arange(64)%3==0;ref[silent]=0
    loss=activity_aware_loss(est,ref,silent,1e-8)
    # Eq.12-14 derivative of the two distinct energy sums.
    expected_grad=torch.where(silent,.005*est/(est[silent].square().sum()+1e-8),
                              (est-ref)/((est[~silent]-ref[~silent]).square().sum()+1e-8))*20/np.log(10)
    grad=float((torch.autograd.grad(loss,est)[0]-expected_grad).abs().max().detach())
    assert max(delta,err,align,grad)<1e-10
    return dict(weight=digest(ck),tiger_separator_max_abs=delta,theoretical_pair_phase_max_abs=err,PSF_cosine_error=align,activity_loss_gradient_max_abs=grad)

if __name__=='__main__':
    torch.set_num_threads(2);torch.manual_seed(118)
    out=dict(MCA=check_mca(),PATSE=check_patse())
    (AUDIT/'spatial_equations.json').write_text(json.dumps(out,indent=2))
