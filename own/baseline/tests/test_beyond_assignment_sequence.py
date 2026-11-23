from itertools import permutations
import torch
from baselines.beyond_der.losses import components


def test_permutation_tuple_indexes_slots_of_one_existence_head():
    activity = torch.tensor([[0., -2., 1.], [3., 0., -4.]], requires_grad=True)
    existence = torch.tensor([.1, 2., -.5], requires_grad=True)
    targets = torch.eye(2)
    assignment = next(pair for pair in permutations(range(3), 2) if pair == (2, 0))
    observed = components(activity, existence, targets, assignment)['matched']
    joint = activity[:, [2, 0]].sigmoid() * existence[[2, 0]].sigmoid()
    expected = torch.nn.functional.binary_cross_entropy(joint, targets)
    torch.testing.assert_close(observed.float(), expected)
    for a, b in zip(torch.autograd.grad(observed, (activity, existence)),
                    torch.autograd.grad(expected, (activity, existence))):
        torch.testing.assert_close(a, b)


def test_paper_minibatch_matches_native_bn_loss_and_gradients():
    from copy import deepcopy
    from baselines.beyond_der.model import EEND, ModelConfig
    from baselines.beyond_der.train import loss_from_output, physical_batch_backward
    torch.manual_seed(1107)
    torch.set_num_threads(1)
    model=EEND(ModelConfig(dim=16,heads=2,ff_dim=32,decoder_layers=1,encoder_layers=1,dropout=0.)).double()
    ref=deepcopy(model)
    x=torch.randn(3,57,23,dtype=torch.double)
    labels=[(torch.rand(57,k)>.45).double() for k in (1,2,3)]
    settings=dict(alpha=2,reduction='speaker',objective='hybrid',pit_domain='first_reference_count')
    value=physical_batch_backward(model,list(zip(x,labels)),settings,None)
    outputs=ref(x)
    losses=[loss_from_output(ref,{k:v[i:i+1] for k,v in outputs.items()},y,settings) for i,y in enumerate(labels)]
    loss=torch.stack(losses)
    loss.mean().backward()
    torch.testing.assert_close(loss.sum().item(),value)
    for a,b in zip(model.parameters(),ref.parameters(),strict=True):
        torch.testing.assert_close(a.grad,b.grad)
    for a,b in zip(model.buffers(),ref.buffers(),strict=True):
        torch.testing.assert_close(a,b)
