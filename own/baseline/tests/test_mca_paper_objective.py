import torch
import pytest
from baselines.mca_dcf_ds.paper_objective import ratio_mask_target,paper_joint_loss


def test_mask_loss_is_not_energy_weighted_magnitude_loss():
    mix=torch.tensor([[[1.,10.]]]);source=torch.tensor([[[[.8,8.]]]])
    target=ratio_mask_target(source,mix)
    masks=torch.tensor([[[[.5,.5]]]],requires_grad=True)
    probabilities=torch.tensor([[[.7,.6]]],requires_grad=True)
    labels=torch.tensor([[[1.,0.]]])
    result=paper_joint_loss(probabilities,labels,masks,target,2.)
    torch.testing.assert_close(result['mask_mae'],torch.tensor(.3))
    assert not torch.allclose(result['mask_mae'],torch.nn.functional.l1_loss(masks*mix[:,None],source))
    result['total'].backward()
    torch.testing.assert_close(masks.grad,torch.full_like(masks,-.5))
    assert torch.isfinite(probabilities.grad).all()


def test_ratio_not_clipped_and_undefined_silence_rejected():
    target=ratio_mask_target(torch.tensor([[[[2.]]]]),torch.tensor([[[1.]]]))
    assert target.item()==2.
    with pytest.raises(ValueError):ratio_mask_target(torch.ones(1,1,1,1),torch.zeros(1,1,1))


def test_alignment_and_nonfinite_loss_rejected():
    activity=torch.ones(1,2,4)*.5;labels=torch.ones_like(activity);masks=torch.ones(1,2,3,4)*.3
    with pytest.raises(ValueError):paper_joint_loss(activity,labels,masks,masks,float('nan'))
    with pytest.raises(ValueError):paper_joint_loss(activity,labels,masks[:,:,:,:3],masks[:,:,:,:3])
