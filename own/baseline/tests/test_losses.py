import torch
import pytest
from baselines.beyond_der.losses import components,objective,hungarian_match,first_stop
from baselines.mca_dcf_ds.components import distillation,shifted_multichannel_sum,mc_features
from baselines.patse.components import pair_features,activity_aware_loss

def test_patse_conv_mcff_channel_permutation_and_gradient():
 from baselines.patse.components import ConvMCFF
 # Kernels here are explicit test-fixture choices, not unpublished paper values.
 model=ConvMCFF(8,12,16,[(3,3),(1,1)],(1,1))
 x=torch.randn(2,4,7,11,8,requires_grad=True)
 y=model(x)
 assert y.shape==(2,7,11,8)
 torch.testing.assert_close(y,model(x[:,[2,0,3,1]]),atol=1e-6,rtol=1e-5)
 y.square().mean().backward()
 assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0

def test_gated_formula_and_gradient():
 l=torch.tensor([[.2,-1.,2.],[-.4,2.,1.],[1.,-.2,0.]],dtype=torch.float64,requires_grad=True)
 z=torch.tensor([.1,.3,-.1],dtype=torch.float64,requires_grad=True);y=torch.tensor([[1.,0.],[0.,1.],[1.,0.]],dtype=torch.float64)
 p=components(l,z,y,[0,1],alpha=2,reduction='duration')
 prob=z[:2].sigmoid()[None]**2*l[:,:2].sigmoid()
 manual=-(y*prob.log()+(1-y)*(1-prob).log()).mean()+.1*torch.nn.functional.softplus(z[2])
 torch.testing.assert_close(p['gated'],manual)
 objective(p).backward();assert torch.isfinite(l.grad).all() and torch.isfinite(z.grad).all()

def test_speaker_weighted_reference():
 l=torch.zeros(4,3,dtype=torch.float64);z=torch.tensor([0.,1.,-1.],dtype=torch.float64);y=torch.tensor([[1.,1.],[0.,1.],[0.,1.],[0.,0.]],dtype=torch.float64)
 p=components(l,z,y,[0,1],reduction='speaker');prob=z[:2].sigmoid()/2
 expected=.5*(-prob.log()-(1-prob).log()).mean()
 torch.testing.assert_close(p['matched'],expected)
 with pytest.raises(ValueError):components(l,z,torch.ones_like(y),[0,1])

def test_hungarian_and_first_stop():
 y=torch.tensor([[1.,0.],[0.,1.],[1.,0.]])
 l=torch.tensor([[-5.,5.,0.],[5.,-5.,0.],[-5.,5.,0.]])
 assert hungarian_match(l,y,[0,1])==[1,0]
 assert first_stop(torch.tensor([5.,-1.,5.]))==1
 assert first_stop(torch.ones(3))==3

def test_paper_kd_is_not_bernoulli_kl():
 logits=torch.tensor([[1.,2.]],requires_grad=True);w=torch.tensor([[.2,.6]],requires_grad=True);y=torch.ones_like(w)
 r=distillation(logits,w,y);expected=(w.detach()*torch.log(w.detach()/logits.sigmoid())).mean()
 torch.testing.assert_close(r['kd'],expected);assert r['kd']<0
 r['total'].backward();assert w.grad is None

def test_adaptation_preserves_delay():
 x=torch.arange(12.).reshape(2,6);out=shifted_multichannel_sum([x],[3],12)
 torch.testing.assert_close(out[:,3:9],x)
 z=torch.ones(1,3,4,5,dtype=torch.complex64);d=torch.ones(1,2,4)
 assert mc_features(z,d).shape==(1,5,4,5)

def test_mc_features_rejects_logits():
 z=torch.ones(1,2,3,4,dtype=torch.complex64)
 with pytest.raises(ValueError,match='probabilities'):
  mc_features(z,torch.tensor([[[-2.,0.,2.]]]))
 assert mc_features(z,torch.tensor([[[-2.,0.,2.]]]).sigmoid()).shape==(1,3,3,4)

def test_patse_pair_encoding():
 z=torch.ones(1,3,4,5,dtype=torch.complex64);p=pair_features(z,torch.zeros(1,3,4))
 assert p.shape==(1,3,4,5,4)
 torch.testing.assert_close(p[0,0,0,0],torch.tensor([1.,0.,0.,1.]))

def test_patse_nonzero_pair_sign_and_activity_loss():
 from baselines.patse.components import theoretical_phase,MCFF,SpatialConditioner
 z=torch.tensor([[[[1j]],[[1+0j]]]])
 p=pair_features(z,torch.zeros(1,1,1))
 torch.testing.assert_close(p.flatten(),torch.tensor([0.,1.,-1.,0.]),atol=1e-6,rtol=0)
 target=theoretical_phase(torch.tensor([.1]),torch.tensor([0.]),torch.tensor([1000.]),340.)
 torch.testing.assert_close(target,torch.tensor([[2*torch.pi*100/340]]))
 estimate=torch.tensor([.1,.2,1.,1.]);reference=torch.tensor([0.,0.,1.,2.]);silent=torch.tensor([True,True,False,False])
 val=activity_aware_loss(estimate,reference,silent,epsilon=1e-8)
 expected=.005*10*torch.log10(torch.tensor(.05+1e-8))-10*torch.log10(torch.tensor(5./(1.+1e-8)))
 torch.testing.assert_close(val,expected)
 # Analytically check residual/channel aggregation with fixed injected operators;
 # the identity fixture is not a proposed learned MCFF architecture.
 class TakeGlobal(torch.nn.Module):
  def forward(self,x):return x[...,x.shape[-1]//2:]
 x=torch.arange(8.).reshape(1,2,1,2,2)
 torch.testing.assert_close(MCFF(torch.nn.Identity(),TakeGlobal())(x),2*x.mean(1))


def test_gated_extreme_logits_are_finite():
 l=torch.tensor([[100.,-100.],[-100.,100.]],requires_grad=True)
 z=torch.tensor([100.,-100.],requires_grad=True);y=torch.eye(2)
 p=components(l,z,y,[0,1],alpha=2);objective(p).backward()
 assert torch.isfinite(l.grad).all() and torch.isfinite(z.grad).all()


@pytest.mark.parametrize("logit", [20., 100., 120., 1000.])
def test_gated_silent_frame_keeps_large_logit_penalty_and_gradient(logit):
    import math
    activity = torch.full((2, 1), logit, requires_grad=True)
    existence = torch.full((1,), logit, requires_grad=True)
    y = torch.tensor([[0.], [1.]])
    loss = components(activity, existence, y, [0], alpha=2.)['matched']
    loss.backward()
    assert abs(loss.item() - (logit - math.log(3.)) / 2) < 1e-6
    torch.testing.assert_close(activity.grad[0], torch.tensor([1/6]))
    torch.testing.assert_close(existence.grad, torch.tensor([1/3]))
