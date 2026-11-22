import torch
import pytest
from baselines.beyond_der.model import EEND, ModelConfig, decode_segments
from baselines.beyond_der.data import chunk_shuffle, targets


def test_full_architecture_and_temporal_edges():
    torch.set_num_threads(2)
    for head in ('ta', 'eda'):
        model = EEND(ModelConfig(attractor=head)).eval()
        with torch.no_grad():
            for t in (11, 99, 100, 101):
                out = model(torch.randn(1, t, 23), generator=torch.Generator().manual_seed(1))
                assert out['activity_logits'].shape == (1, t, 9)
                assert out['encoded'].shape == (1, (t+9)//10, 256)
                assert torch.isfinite(out['activity_logits']).all()
                expected = out['frame_embeddings'] @ torch.nn.functional.normalize(out['attractors'], dim=-1).transpose(1, 2)
                torch.testing.assert_close(out['activity_logits'], expected)


def test_summary_token_bypasses_convolution():
    model = EEND().eval()
    lengths = []
    hook = model.encoder.blocks[0].conv.register_forward_pre_hook(lambda m, args: lengths.append(args[0].shape[1]))
    with torch.no_grad():
        model(torch.randn(1, 101, 23))
    hook.remove()
    assert lengths == [11]  # not 12: the CSV must never enter the convolution


def test_ta_conditioning_and_nonmonotonic_first_stop():
    model = EEND().eval()
    encoded = torch.randn(1, 13, 256)
    with torch.no_grad():
        a, _ = model.attractor(encoded, torch.zeros(1, 256))
        b, _ = model.attractor(encoded, torch.randn(1, 256))
    assert not torch.allclose(a, b)
    output = dict(activity_logits=torch.tensor([[[10.,10.,10.],[-10.,10.,10.]]]),
                  existence_logits=torch.tensor([[10.,-10.,10.]]))
    count, seg = decode_segments(output, .02)
    assert count == 1 and seg == [dict(speaker='spk0', start=0., end=.01)]


def test_eda_existence_detaches_encoder_only():
    model = EEND(ModelConfig(attractor='eda')).train()
    out = model(torch.randn(1, 101, 23))
    out['existence_logits'].sum().backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert model.attractor.encoder.weight_ih_l0.grad.abs().sum() > 0
    assert model.attractor.decoder.weight_ih_l0.grad.abs().sum() > 0


def test_chunk_shuffle_and_frame_alignment():
    x = torch.arange(2073.)[:, None]; y = x*2
    a, b = chunk_shuffle(x, y, torch.Generator().manual_seed(4), probability=1.)
    torch.testing.assert_close(b, a*2)
    torch.testing.assert_close(a[:, 0].sort().values, x[:, 0])
    target, speakers = targets([dict(speaker='a', start=.01, end=.03), dict(speaker='b', start=.02, end=.04)], 5)
    assert speakers == ['a','b']
    torch.testing.assert_close(target, torch.tensor([[0.,0.],[1.,0.],[1.,1.],[0.,1.],[0.,0.]]))
