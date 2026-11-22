import pytest
import torch
from baselines.mca_dcf_ds.components import clean_spatial_prior


def test_overlap_gate_does_not_require_spatial_nsd_speaker_correspondence():
    # Eight spatial slots can be gated by a four-stream NSD overlap decision.
    masks=torch.full((8,4,5),.7)
    nsd=torch.tensor([[.9,.9,0.,0.],[0.,.9,0.,0.],[0.,0.,.9,0.],[0.,0.,0.,0.]])
    result=clean_spatial_prior(masks,nsd)
    assert result.shape==(8,4)
    torch.testing.assert_close(result,torch.tensor([True,False,True,True]).expand(8,4))
    torch.testing.assert_close(result,clean_spatial_prior(masks,nsd[[2,1,3,0]]))


def test_prior_rejects_logits_and_misaligned_time():
    with pytest.raises(ValueError,match='probabilities'):
        clean_spatial_prior(torch.ones(2,4,3),torch.full((4,4),2.))
    with pytest.raises(ValueError,match='time'):
        clean_spatial_prior(torch.ones(2,4,3),torch.ones(2,5))
