import math
import pytest
import torch
from baselines.arraydps.paper_sampler import normalized_guidance,paper_flags,sampler_class
from baselines.arraydps.guidance_ablation import code_scaled


def test_separate_normalization_not_combined_gradient():
    a=torch.tensor([[3.,0.],[4.,0.]])
    b=torch.tensor([[0.,12.],[0.,16.]])
    scale=2*math.sqrt(2)/.5
    expected=scale*(a/5+1.3*b/20)
    actual=normalized_guidance(a,.5)+1.3*normalized_guidance(b,.5)
    torch.testing.assert_close(actual,expected)
    assert not torch.allclose(actual,normalized_guidance(a+1.3*b,.5))
    torch.testing.assert_close(normalized_guidance(a*11,.5),normalized_guidance(a,.5))
    torch.testing.assert_close(normalized_guidance(a*0,.5),a*0)


def test_paper_boundary_resolution():
    assert paper_flags(100)==(True,True)
    assert paper_flags(101)==(False,True)
    assert paper_flags(200)==(False,True)
    assert paper_flags(201)==(False,False)
    with pytest.raises(ValueError):normalized_guidance(torch.ones(2,3),0.)


def test_independent_ablation_retains_released_denominator():
    g=torch.tensor([[1e-7,0.],[0.,0.]])
    expected=2*g/(torch.linalg.vector_norm(g)/math.sqrt(2)*.3+1e-6)
    torch.testing.assert_close(code_scaled(g,.3,2.),expected)
    assert not torch.allclose(code_scaled(g,.3,2.),normalized_guidance(g,.3))


def test_ablation_retains_original_clipping_when_reference_is_inactive():
    # Execute the literal upstream score method without importing its CUDA/IVA
    # dependencies. With only one guidance term, the intervention must vanish.
    import ast
    from pathlib import Path
    from baselines.arraydps.guidance_ablation import sampler_class as ablation_class
    source=ast.parse(Path('vendor/arraydps/src/sampler_spatial_v1_reverb_iva_8kHz.py').read_text())
    method=next(n for n in ast.walk(source) if isinstance(n,ast.FunctionDef) and n.name=='get_score_rec_guidance')
    namespace={'torch':torch}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'upstream_score','exec'),namespace)
    class Base:pass
    obj=ablation_class(Base)()
    obj.n_spks=2;obj.xi=2.;obj.ref_loss_weight=1.3;obj.model=None
    obj.ref_loss_snr_threshold=20.;obj.ref_loss_max_step=200;obj.treshold_on_grads=1.
    class Denoiser:
        def denoiser(self,x,model,t):return .6*x
    class Spatializer:
        def __call__(self,sources,y,filt):return None,sources[:,:,None,:].repeat(1,1,2,1)
        def calc_snr(self,y,estimate):return torch.tensor(-10.)
    obj.diff_params=Denoiser();obj.spatialization=Spatializer()
    x=torch.tensor([[.2,.4,.7],[.3,-.1,.5]])
    # Large and small residuals exercise both clipped and unclipped coordinates.
    y=torch.tensor([[[4.,.18,.7],[4.,.18,.7]]]);sigma=torch.tensor(.4)
    upstream=namespace['get_score_rec_guidance'](obj,x.clone(),y,sigma,200)
    actual=obj.get_score_rec_guidance(x.clone(),y,sigma,200)
    torch.testing.assert_close(actual,upstream)


def test_posterior_gradient_against_analytic_denoiser():
    # Linear denoiser + nonidentical microphone transfers gives an independent
    # closed-form gradient of both losses; checks backprop through spatializer.
    class Dummy:
        pass
    sampler=sampler_class(Dummy)()
    sampler.n_spks=2;sampler.xi=2.;sampler.ref_loss_weight=1.3;sampler.model=None
    class Denoiser:
        def denoiser(self,x,model,t):return x*.6
    sampler.diff_params=Denoiser()
    gains=torch.tensor([[[[1.],[2.]],[[.5],[3.]]]])
    sampler.spatialization=lambda sources,y,filt:(None,sources[:,:,None,:]*gains)
    x=torch.tensor([[.2,.4,.7],[.3,-.1,.5]])
    y=torch.tensor([[[.8,.1,.9],[1.1,.2,1.5]]]);sigma=torch.tensor(.4)
    estimate=.6*x
    error=(estimate[None,:,None,:]*gains).sum(1)-y
    ga=(2*.6*(error[:,None,:,:]*gains).sum(2))[0]
    gr=(2*.6*(estimate.sum(0)-y[0,0])).expand_as(x)
    expected=(estimate-x)/sigma**2-normalized_guidance(ga,sigma)-1.3*normalized_guidance(gr,sigma)
    actual=sampler.get_score_rec_guidance(x,y,sigma,100)
    torch.testing.assert_close(actual,expected)
    actual=sampler.get_score_rec_guidance(x,y,sigma,201)
    torch.testing.assert_close(actual,(estimate-x)/sigma**2-normalized_guidance(ga,sigma))
