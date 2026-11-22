import copy
import torch
from baselines.beyond_der.model import EEND, ModelConfig
from baselines.beyond_der.physical_batch import forward_recordings


def test_unequal_recordings_eval_and_equal_recordings_training():
    torch.manual_seed(10)
    torch.set_num_threads(1)
    net = EEND(ModelConfig(dim=16, ff_dim=32, encoder_layers=2, decoder_layers=1, dropout=0.)).double()
    x = torch.randn(3, 47, 23, dtype=torch.double)
    twin = copy.deepcopy(net)
    reference = net(x)
    actual = forward_recordings(twin, list(x))
    for key in reference:
        torch.testing.assert_close(torch.cat([r[key] for r in actual]), reference[key])
    reference['activity_logits'].square().sum().backward()
    sum(r['activity_logits'].square().sum() for r in actual).backward()
    for a, b in zip(twin.parameters(), net.parameters(), strict=True):
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad)
    for a, b in zip(twin.buffers(), net.buffers(), strict=True):
        torch.testing.assert_close(a, b)
    twin.eval()
    ragged = [x[0], x[1, :23], x[2, :33]]
    for example, row in zip(ragged, forward_recordings(twin, ragged), strict=True):
        for key, value in twin(example[None]).items():
            torch.testing.assert_close(row[key], value)
