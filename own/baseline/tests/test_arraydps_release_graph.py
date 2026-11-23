import torch

from baselines.arraydps.run import configure_inference_prior


def test_guidance_preserves_author_parameter_graph_without_updating_weights():
    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Tanh())
    default = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Tanh())
    default.load_state_dict(model.state_dict())
    x = torch.tensor([0.25, 0.5, -0.25], requires_grad=True)
    assert configure_inference_prior(model, 'official_code')
    assert model.training == default.training
    assert [p.requires_grad for p in model.parameters()] == [p.requires_grad for p in default.parameters()]
    before = [p.detach().clone() for p in model.parameters()]
    actual = torch.autograd.grad(model(x).sum(), x)[0]
    expected = torch.autograd.grad(default(x).sum(), x)[0]
    torch.testing.assert_close(actual, expected)
    for p, saved in zip(model.parameters(), before, strict=True):
        assert p.grad is None
        torch.testing.assert_close(p, saved)


def test_legacy_and_paper_ablation_graph_are_replayable():
    for recipe, legacy in [('official_code', True), ('paper_c2_qualified', False)]:
        model = torch.nn.Linear(2, 3)
        assert not configure_inference_prior(model, recipe, legacy)
        assert not model.training and all(not p.requires_grad for p in model.parameters())
        x = torch.ones(2, requires_grad=True)
        assert torch.isfinite(torch.autograd.grad(model(x).sum(), x)[0]).all()
