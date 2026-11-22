import torch
import pytest
from baselines.patse.model import phases_from_geometry, SpatialEncoder, ReconstructionConfig
from baselines.patse.components import pair_features


def test_plane_wave_phase_sign_and_pair_relative_geometry():
    xyz = torch.tensor([[[0., 0., 0.], [.03, 0., 0.], [0., .04, 0.]]])
    direction = torch.tensor([[1., 0., 0.]])
    frequencies = torch.tensor([0., 1000., 3000.])
    phase = phases_from_geometry(xyz, direction, frequencies, 343.)
    channel_phase = 2*torch.pi/343*(xyz*direction[:, None]).sum(-1)[..., None]*frequencies
    spectra = torch.polar(torch.ones_like(channel_phase), channel_phase)[..., None]
    f = pair_features(spectra, phase)
    assert torch.allclose(f[..., 2], torch.zeros_like(f[..., 2]), atol=1e-6)
    assert torch.allclose(f[..., 3], torch.ones_like(f[..., 3]), atol=1e-6)
    assert torch.allclose(phase[:, 1], torch.zeros_like(phase[:, 1]))  # y-axis pair: broadside
    with pytest.raises(ValueError, match='unit'):
        phases_from_geometry(xyz, direction*2, frequencies, 343.)


def test_spatial_encoder_preserves_target_dependence_and_gradients():
    # Small isolated unit, never used as an experimental network.
    torch.manual_seed(2026)
    model = SpatialEncoder([2, 3], 8, ReconstructionConfig(spatial_heads=2, spatial_dropout=0.))
    spectra = torch.randn(1, 3, 5, 7, dtype=torch.complex64)
    phase = torch.zeros(1, 3, 5, requires_grad=True)
    output = model(spectra, phase)
    assert output.shape == (1, 2, 7, 8)
    assert not torch.allclose(output, model(spectra, phase+1.))
    output.square().mean().backward()
    assert torch.isfinite(phase.grad).all() and phase.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_activation_recomputation_preserves_dropout_and_parameter_gradients():
    from dataclasses import replace
    config = ReconstructionConfig(spatial_heads=2, spatial_dropout=.1)
    checkpointed = SpatialEncoder([2, 3], 8, config).train()
    retained = SpatialEncoder([2, 3], 8, replace(config, spatial_activation_checkpointing=False)).train()
    retained.load_state_dict(checkpointed.state_dict())
    spectra = torch.randn(1, 3, 5, 7, dtype=torch.complex64)
    phases = torch.randn(1, 3, 5)
    torch.manual_seed(19)
    y1 = checkpointed(spectra, phases)
    y1.square().mean().backward()
    torch.manual_seed(19)
    y2 = retained(spectra, phases)
    y2.square().mean().backward()
    torch.testing.assert_close(y1, y2, rtol=0, atol=0)
    for first, second in zip(checkpointed.parameters(), retained.parameters()):
        torch.testing.assert_close(first.grad, second.grad, rtol=0, atol=0)
