import pytest
import torch

from baselines.patse.session_inference import chunk_plan,extract_session


def test_patse_midpoint_plan_covers_real_samples_once():
    for length in [1,63999,64000,64001,87200,160000,160001]:
        plan=chunk_plan(length,64000,32000)
        coverage=torch.zeros(length,dtype=torch.int32)
        for row in plan:
            assert row['start']<=row['keep_start']<row['keep_end']<=row['real_end']
            coverage[row['keep_start']:row['keep_end']]+=1
        assert torch.all(coverage==1)


def test_patse_target_order_and_tail_are_preserved_by_direct_concatenation():
    class Probe(torch.nn.Module):
        sample_rate=10
        def forward(self,x,phase):
            return x[:,0]*phase[:,0,0,None]
    model=Probe().eval()
    x=torch.stack([torch.arange(107.),-torch.arange(107.)])
    phases=torch.tensor([[[2.]],[[3.]]])
    output,metadata=extract_session(model,x,phases,seam_policy='midpoint_cut_with_zero_tail_padding')
    torch.testing.assert_close(output,torch.stack([2*x[0],3*x[0]]),rtol=0,atol=0)
    assert not metadata['permutation_alignment']
    assert metadata['chunks'][-1]['right_padding']>0
    with pytest.raises(ValueError,match='explicit'):
        extract_session(model,x,phases,seam_policy='unspecified')
