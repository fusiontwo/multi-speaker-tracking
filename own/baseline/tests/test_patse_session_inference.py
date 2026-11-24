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


def test_dialogue_loss_gradient_uses_pure_silence_and_pure_speech_windows():
    from baselines.patse.components import activity_aware_loss
    from scripts.train_patse_dialogue_loss import estimate_dialogue

    class Gain(torch.nn.Module):
        sample_rate = 10

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.75))

        def forward(self, wave, phase):
            return self.weight * wave[:, 0] * phase[:, 0, 0, None]

    model = Gain()
    x = torch.ones((2, 105))
    phase = torch.ones(1, 1)
    silence = torch.arange(x.shape[-1]) < 48
    ref = (~silence).float()
    direct = model(x[None], phase[None])[0]
    expected = activity_aware_loss(direct, ref, silence, 1e-8)
    expected_gradient, = torch.autograd.grad(expected, model.weight)
    windowed = estimate_dialogue(model, x, phase)
    actual = activity_aware_loss(windowed, ref, silence, 1e-8)
    gradient, = torch.autograd.grad(actual, model.weight)
    torch.testing.assert_close(windowed, direct, rtol=0, atol=0)
    torch.testing.assert_close(gradient, expected_gradient)
